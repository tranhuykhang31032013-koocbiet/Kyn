#!/usr/bin/env sh
set -eu

REPO="tranhuykhang31032013-koocbiet/Kyn"
INSTALL_DIR="${KYN_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Linux)
    case "$ARCH" in
      x86_64|amd64) ASSET="kyn-linux-x64.tar.gz" ;;
      *) echo "Unsupported Linux architecture: $ARCH" >&2; exit 1 ;;
    esac
    ;;
  Darwin)
    case "$ARCH" in
      arm64|aarch64) ASSET="kyn-macos-arm64.tar.gz" ;;
      *) echo "Unsupported macOS architecture: $ARCH" >&2; exit 1 ;;
    esac
    ;;
  *)
    echo "Unsupported OS: $OS (use scripts/install.ps1 on Windows)" >&2
    exit 1
    ;;
esac

echo "Fetching latest Kyn release info..."
TAG="${KYN_VERSION:-}"
if [ -z "$TAG" ]; then
  TAG="$(curl -fsSL "https://api.github.com/repos/$REPO/releases" | grep -m1 '"tag_name":' | sed -E 's/.*"([^"]+)".*/\1/')"
fi
if [ -z "$TAG" ]; then
  echo "Could not find a GitHub Release for $REPO" >&2
  exit 1
fi

URL="https://github.com/$REPO/releases/download/$TAG/$ASSET"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading Kyn $TAG ($ASSET)..."
curl -fL "$URL" -o "$TMP_DIR/$ASSET"
tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR"

mkdir -p "$INSTALL_DIR"
install -m 755 "$TMP_DIR/kyn" "$INSTALL_DIR/kyn"
if [ -f "$TMP_DIR/kyn-engine" ]; then
  install -m 755 "$TMP_DIR/kyn-engine" "$INSTALL_DIR/kyn-engine"
fi

echo ""
echo "Installed Kyn $TAG to $INSTALL_DIR"
case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *) echo "Add to PATH: export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
esac
echo "Run: kyn --version"
