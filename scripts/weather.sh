#!/bin/bash
# Get current weather (uses wttr.in, auto-detects location)
WEATHER_CITY="${WEATHER_CITY:-}"
curl -s "wttr.in/${WEATHER_CITY}?format=%l:+%C+%t+%h+%w&lang=pl" 2>&1
echo ""
curl -s "wttr.in/${WEATHER_CITY}?format=3" 2>&1
