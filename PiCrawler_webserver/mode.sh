#!/bin/bash
# Switch the PiCrawler between the two modes. Only one can hold camera + servos.
#   mode.sh web    -> stop picrawler-voice, start picrawler-web  (phone / browser control)
#   mode.sh voice  -> stop picrawler-web, start picrawler-voice  (local wake word, as after boot)
case "$1" in
  web)
    sudo systemctl stop picrawler-voice
    sudo systemctl start picrawler-web
    ;;
  voice)
    sudo systemctl stop picrawler-web
    sudo systemctl start picrawler-voice
    ;;
  status)
    echo "picrawler-voice: $(systemctl is-active picrawler-voice)"
    echo "picrawler-web:   $(systemctl is-active picrawler-web)"
    ;;
  *)
    echo "usage: $0 web|voice|status"
    exit 2
    ;;
esac
