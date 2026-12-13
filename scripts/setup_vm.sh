#!/usr/bin/env bash
# One-time setup of an Ubuntu 24.04 cloud VM (e.g. AWS EC2 t3.medium, 4 GB RAM, 30 GB disk)
# that runs BOTH Jenkins (:8080) and the Food-101 app container (:8000).
# Security group inbound: 22, 8080 (Jenkins + GitHub webhook), 8000 (app).
# Run:  sudo bash scripts/setup_vm.sh
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive

# 2 GB swap: docker build + torch on a 4 GB box is tight
if ! swapon --show | grep -q swapfile; then
    fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
    echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

rm -f /etc/apt/sources.list.d/jenkins.list /etc/apt/sources.list.d/docker.list  # safe re-runs
apt-get update
apt-get install -y ca-certificates curl gnupg git python3 python3-pip python3-venv fontconfig openjdk-21-jre-headless

# Docker
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    > /etc/apt/sources.list.d/docker.list
# Jenkins LTS
curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key -o /etc/apt/keyrings/jenkins-keyring.asc
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
    > /etc/apt/sources.list.d/jenkins.list
apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin jenkins

# Kaggle CLI for everyone (Jenkins runs builds as user "jenkins")
python3 -m venv /opt/kaggle && /opt/kaggle/bin/pip install -q --upgrade pip "kaggle>=2.0" six
ln -sf /opt/kaggle/bin/kaggle /usr/local/bin/kaggle

usermod -aG docker jenkins
usermod -aG docker "${SUDO_USER:-ubuntu}" || true
systemctl enable --now docker jenkins
systemctl restart jenkins

echo "Jenkins initial admin password:"
cat /var/lib/jenkins/secrets/initialAdminPassword
