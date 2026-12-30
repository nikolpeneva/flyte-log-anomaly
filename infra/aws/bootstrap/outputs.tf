output "account_id" {
  value = data.aws_caller_identity.current.account_id
}

output "region" {
  value = var.region
}

output "state_bucket" {
  description = "Put this in the backend block of infra/aws/."
  value       = aws_s3_bucket.tfstate.bucket
}