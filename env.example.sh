# Copy to env.sh in the lab root, then: source ./env.sh
export AWS_REGION=us-east-1
export AWS_DEFAULT_REGION="$AWS_REGION"
# Test Ergo first; explicitly choose a validated Nova profile if necessary.
export BEDROCK_MODEL_ID=global.amazon.ergo-1.0
# Alternative example: us.amazon.nova-pro-v1:0
# With Nova also set MODEL_MAX_TOKENS to a supported value, for example 4096.
export MODEL_MAX_TOKENS=8192
# Leave unset unless the chosen model accepts this parameter.
export MODEL_TEMPERATURE=
export MODEL_ADDITIONAL_FIELDS='{}'
export MODEL_CACHING=auto
export PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR="$PWD/.cache/pip"
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/uv-python"
export XDG_CACHE_HOME="$PWD/.cache"
export TMPDIR="$PWD/.task_tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
mkdir -p "$TMPDIR"
# Use the EC2 instance role in the cloud. For local temporary credentials, use
# the usual AWS credential chain; never put fixed access keys in this file.
