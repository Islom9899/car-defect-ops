# AWS'da bitta server va unga kerak bo'lgan eng kam narsa.
#   cd deploy/aws && terraform init && terraform apply      quradi, oldin nima qilishini ko'rsatib so'raydi
#   terraform destroy                                       hammasini o'chiradi: hisoblagich to'xtaydi
terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 6.0" }
  }
}

variable "region" { default = "ap-northeast-1" }         # Tokio: server, ombor va LLM shu yerda
variable "server" { default = "t4g.large" }              # 2 yadro, 8 GB xotira, ARM: Mac'dagi kabi
variable "llm" { default = "qwen.qwen3-235b-a22b-2507" } # server faqat shu LLM'dan so'ray oladi
variable "image" {                                       # Ubuntu 24.04: AWS eng yangisini shu manzilda saqlaydi
  default = "/aws/service/canonical/ubuntu/server/24.04/stable/current/arm64/hvm/ebs-gp3/ami-id"
}

provider "aws" {
  region = var.region
  default_tags { tags = { Project = "car-defect-ops" } }
}

# 1. OMBOR: loyiha shu yerdan serverga o'tadi, tungi zaxiralar shu yerga tushadi
resource "aws_s3_bucket" "box" {
  bucket_prefix = "car-defect-ops-" # davomini AWS qo'shadi: nom butun dunyoda yagona bo'lishi shart
  force_destroy = true              # destroy ichidagi fayllarni ham o'chirsin (kompaniyada: false)
}

resource "aws_s3_bucket_versioning" "box" { # fayl ustidan yozilsa ham, eski nusxasi qoladi
  bucket = aws_s3_bucket.box.id
  versioning_configuration { status = "Enabled" }
}

# 2. RUXSAT: server nima qila oladi? Yozilmagan hamma narsa taqiqlangan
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
      { # omborga qo'yadi va o'qiydi, lekin o'chira olmaydi
        Effect   = "Allow"
        Action   = ["s3:PutObject", "s3:GetObject", "s3:ListBucket"]
        Resource = [aws_s3_bucket.box.arn, "${aws_s3_bucket.box.arn}/*"]
      },
      { # faqat shu LLM'dan javob so'ray oladi
        Effect    = "Allow"
        Action    = "bedrock-mantle:CreateInference"
        Resource  = "arn:aws:bedrock-mantle:${var.region}:*:project/*"
        Condition = { StringEquals = { "bedrock-mantle:Model" = var.llm } }
      },
      { # LLM kaliti saqlanmaydi: server uni o'z rolidan yasaydi va ishlatadi
        Effect   = "Allow"
        Action   = ["bedrock-mantle:CallWithBearerToken", "bedrock:CallWithBearerToken"]
        Resource = "*"
      },
    ]
  })
}

resource "aws_iam_role_policy_attachment" "door" { # SSM: serverga portsiz kirish yo'li
  role       = aws_iam_role.server.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "server" {
  name_prefix = "car-defect-ops-"
  role        = aws_iam_role.server.name
}

# 3. TARMOQ: ichkaridan tashqariga yo'l bor, tashqaridan ichkariga birorta ham eshik yo'q
resource "aws_security_group" "server" {
  name_prefix = "car-defect-ops-"
  ingress     = [] # kimdir konsolda qo'lda eshik ochsa, keyingi apply uni yopadi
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
    http_tokens                 = "required" # rol kalitini faqat yangi, himoyalangan yo'l bilan so'rasa bo'ladi
    http_put_response_hop_limit = 2          # 2: konteyner ichidagi dastur ham so'ray olsin
  }
  lifecycle { ignore_changes = [ami] } # Ubuntu'ning yangisi chiqsa, server buzilib qayta qurilmasin
}

output "server" { value = aws_instance.server.id }
output "box" { value = "s3://${aws_s3_bucket.box.bucket}" }
