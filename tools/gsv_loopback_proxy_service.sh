#!/system/bin/sh

BINARY=/data/adb/gsv-loopback-proxy
LOG=/data/local/tmp/gsv-loopback-proxy.log
APP=ai.gsv.mobile
PORT=5000

if ! pidof gsv-loopback-proxy >/dev/null 2>&1; then
    nohup "$BINARY" $PORT $PORT >>"$LOG" 2>&1 &
fi

(
    sleep 25
    for attempt in 1 2 3; do
        if ss -ltn 2>/dev/null | grep -q '127.0.0.2:5000'; then
            break
        fi
        am start -n "$APP/.MainActivity" --ez start_api true --ei api_port $PORT >>"$LOG" 2>&1
        sleep 15
    done
) &
