# One server on AWS and the minimum it needs.
#   cd deploy/aws && terraform init && terraform apply      builds it, shows the plan and asks first
#   terraform destroy                                       removes everything: the meter stops
terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 6.0" }
  }
}

variable "region" { default = "ap-northeast-1" } # Tokyo: the LLM we need is here too
variable "server" { default = "t4g.large" }      # 2 cores, 8 GB of memory, ARM: like the Mac
variable "models" { default = ["mistral.ministral-3-8b-instruct", "amazon.titan-embed-text-v2:0"] }
variable "image" { # Ubuntu 24.04. AWS keeps the id of its newest image at this address
  default = "/aws/service/canonical/ubuntu/server/24.04/stable/current/arm64/hvm/ebs-gp3/ami-id"
}

provider "aws" {
  region = var.region
  default_tags { tags = { Project = "car-defect-ops" } }
}

# 1. BUCKET: the project travels to the server through it, the nightly backups land here
resource "aws_s3_bucket" "box" {
  bucket_prefix = "car-defect-ops-" # AWS adds the rest: the name must be unique in the whole world
  force_destroy = true              # destroy also removes the files inside (in a company: false)
}

resource "aws_s3_bucket_versioning" "box" { # an overwritten file keeps its old version
  bucket = aws_s3_bucket.box.id
  versioning_configuration { status = "Enabled" }
}

# 2. PERMISSIONS: what may the server do? Everything not listed is forbidden
resource "aws_iam_role" "server" {
  name_prefix = "car-defect-ops-"
  assume_role_policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "sts:AssumeRole", Principal = { Service = "ec2.amazonaws.com" } }]
  })
}

resource "aws_iam_role_policy" "server" {
  role = aws_iam_role.server.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { # may put and read files in the bucket, but not delete them
        Effect   = "Allow"
        Action   = ["s3:PutObject", "s3:GetObject", "s3:ListBucket"]
        Resource = [aws_s3_bucket.box.arn, "${aws_s3_bucket.box.arn}/*"]
      },
      { # only these two LLMs: one writes answers, the other makes vectors
        Effect   = "Allow"
        Action   = "bedrock:InvokeModel"
        Resource = [for name in var.models : "arn:aws:bedrock:${var.region}::foundation-model/${name}"]
      },
      { # no stored LLM key: the server makes it from its own role
        Effect   = "Allow"
        Action   = "bedrock:CallWithBearerToken"
        Resource = "*"
      },
    ]
  })
}

resource "aws_iam_role_policy_attachment" "door" { # SSM: a way into the server without open ports
  role       = aws_iam_role.server.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "server" {
  name_prefix = "car-defect-ops-"
  role        = aws_iam_role.server.name
}

# 3. NETWORK: a way out, but not a single door in
resource "aws_security_group" "server" {
  name_prefix = "car-defect-ops-"
  ingress     = [] # if somebody opens a door by hand in the console, the next apply closes it
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# 4. SERVER
data "aws_ssm_parameter" "image" { name = var.image }

resource "aws_instance" "server" {
  ami                    = data.aws_ssm_parameter.image.insecure_value
  instance_type          = var.server
  iam_instance_profile   = aws_iam_instance_profile.server.name
  vpc_security_group_ids = [aws_security_group.server.id]
  user_data              = <<-EOT
    #!/bin/bash
    apt-get update
    apt-get install -y docker.io docker-compose-v2 docker-buildx make
    snap install aws-cli --classic
  EOT
  root_block_device {
    volume_size = 40
    volume_type = "gp3"
    encrypted   = true
  }
  metadata_options {
    http_tokens                 = "required" # the role key only over the new, protected way
    http_put_response_hop_limit = 2          # 2: programs inside containers may ask too
  }
  lifecycle { ignore_changes = [ami] } # a newer Ubuntu image must not rebuild the server
}

output "server" { value = aws_instance.server.id }
output "box" { value = "s3://${aws_s3_bucket.box.bucket}" }
