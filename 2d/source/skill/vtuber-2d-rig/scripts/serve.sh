#!/bin/bash
# 리깅한 캐릭터가 들어 있는 Studio(빌드본)를 6000번 포트로 띄운다.
# 공개 주소: https://ahnbi4.suwon.ac.kr:5400/$JUPYTERHUB_USER/   (로그인 없이 누구나 볼 수 있음 — 끄려면: pkill -f "http.server 6000")
cd "$(dirname "$0")/studio/repo/dist" || exit 1
exec python3 -m http.server 6000 --bind 0.0.0.0
