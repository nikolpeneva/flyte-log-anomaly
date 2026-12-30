# Bootstrap: the resources every other Terraform configuration depends on.
#   1. An S3 bucket for the remote Terraform state of infra/aws/ (week 5+).
#   2. A monthly AWS budget with e-mail alerts.

terraform {
  required_version = ">= 1.11"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region  = var.region
  profile = var.aws_profile

  default_tags {
    tags = {
      Project   = "logad"
      ManagedBy = "terraform"
      Stack     = "bootstrap"
    }
  }
}