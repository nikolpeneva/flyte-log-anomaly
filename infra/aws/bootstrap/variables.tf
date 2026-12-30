variable "region" {
  description = "AWS region for everything in this project."
  type        = string
  default     = "eu-north-1"
}

variable "aws_profile" {
  description = "Profile from ~/.aws/config that Terraform authenticates with."
  type        = string
  default     = "logad-tf"
}

variable "alert_email" {
  description = "Where budget alerts are sent."
  type        = string
}

variable "monthly_budget_usd" {
  description = "Monthly cost budget in USD. Alerts at 50% and 80% actual, 100% forecasted."
  type        = number
  default     = 150
}