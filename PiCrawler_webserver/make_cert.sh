#!/bin/bash
# Self-signed TLS certificate for the web control page (needed for the phone
# microphone: browsers allow it only on https pages).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)/certs"
IP="${1:-127.0.0.1}"
# pass the Pi's LAN IP so the phone can open the page: ./make_cert.sh 192.168.x.x
mkdir -p "$DIR"
chmod 700 "$DIR"
openssl req -x509 -newkey rsa:2048 -nodes -days 825 \
  -keyout "$DIR/key.pem" -out "$DIR/cert.pem" \
  -subj "/CN=picrawler" \
  -addext "subjectAltName=IP:${IP},IP:127.0.0.1,IP:192.168.4.1,DNS:picrawler.local"
# 192.168.4.1 is the fixed address of the Picrawler WiFi access point mode
chmod 600 "$DIR/key.pem"
echo "cert: $DIR/cert.pem (IP ${IP})"
