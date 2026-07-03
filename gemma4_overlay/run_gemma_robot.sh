#!/bin/bash

if [ -f ~/.bashrc ]; then
    source ~/.bashrc
fi

# Address of the model-server computer running llama-server (Gemma 4). Defaults to loopback.
# Before running, set this to the model server's LAN IP/hostname, e.g.:
#   export GEMMA_HOST=192.168.x.x
GEMMA_HOST="${GEMMA_HOST:-127.0.0.1}"

echo -e "\033[36m=== Gemma M3Pro Robot Startup & Diagnostic Script ===\033[0m"

# 2. Cleanup stale/duplicate processes
echo -e "\033[33m[1/6] Cleaning up stale ROS nodes & launch managers...\033[0m"
pkill -9 -f largemodel_control.launch.py 2>/dev/null
pkill -9 -f model_service 2>/dev/null
pkill -9 -f action_service 2>/dev/null
pkill -9 -f camera_container 2>/dev/null
echo "Cleanup done."

# 3. Verify / Start Gemma HTTP Proxy
echo -e "\033[33m[2/6] Verifying Gemma HTTP Proxy...\033[0m"
PROXY_PID=$(pgrep -f gemma_http_proxy.py)
if [ -z "$PROXY_PID" ]; then
    echo "Gemma HTTP Proxy is not running. Starting it..."
    PYTHONUNBUFFERED=1 python3 /home/jetson/gemma_http_proxy.py --listen-host 0.0.0.0 --listen-port 18080 --target-host "$GEMMA_HOST" --target-port 8080 > /home/jetson/gemma_proxy.log 2>&1 &
    sleep 2
    PROXY_PID=$(pgrep -f gemma_http_proxy.py)
    if [ -n "$PROXY_PID" ]; then
        echo "Gemma HTTP Proxy started successfully (PID: $PROXY_PID)."
    else
        echo "Failed to start Gemma HTTP Proxy! Check /home/jetson/gemma_proxy.log"
    fi
else
    echo "Gemma HTTP Proxy is already running (PID: $PROXY_PID)."
fi

# 4. Check Gemma Endpoint Connectivity
echo -e "\033[33m[3/6] Verifying Gemma Endpoint Connectivity...\033[0m"
curl -s -o /dev/null -w "%{http_code}" http://localhost:18080/v1/models > /tmp/gemma_conn_status
CONN_STATUS=$(cat /tmp/gemma_conn_status)
if [ "$CONN_STATUS" = "200" ]; then
    echo "Gemma model endpoint is reachable and returned HTTP 200."
else
    echo "WARNING: Gemma model endpoint returned status $CONN_STATUS. Make sure llama.cpp is running on the model-server computer!"
fi

# 5. Verify / Start micro-ROS Agent
echo -e "\033[33m[4/6] Verifying micro-ROS Agent...\033[0m"
MICROROS_PID=$(pgrep -f micro_ros_agent)
if [ -z "$MICROROS_PID" ]; then
    echo "micro-ROS Agent is not running. Starting it..."
    ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/myserial -b 2000000 > /home/jetson/micro_ros_agent.log 2>&1 &
    sleep 3
    MICROROS_PID=$(pgrep -f micro_ros_agent)
    if [ -n "$MICROROS_PID" ]; then
        echo "micro-ROS Agent started successfully (PID: $MICROROS_PID)."
    else
        echo "Failed to start micro-ROS Agent!"
    fi
else
    echo "micro-ROS Agent is already running (PID: $MICROROS_PID)."
fi

# 6. Verify Arm Subscriber
echo -e "\033[33m[5/6] Checking for /arm6_joints subscriber...\033[0m"
# Wait up to 5 seconds for subscriber to register
for i in {1..5}; do
    SUB_COUNT=$(ros2 topic info /arm6_joints 2>/dev/null | grep -i "Subscription count" | awk '{print $NF}')
    if [ -n "$SUB_COUNT" ] && [ "$SUB_COUNT" -gt 0 ]; then
        break
    fi
    sleep 1
done

if [ -n "$SUB_COUNT" ] && [ "$SUB_COUNT" -gt 0 ]; then
    echo "Found /arm6_joints subscriber (Count: $SUB_COUNT). Arm is ready!"
else
    echo "WARNING: No subscriber found for /arm6_joints. Action service may block waiting for the arm!"
fi

pactl set-source-mute alsa_input.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.mono-fallback 0 2>/dev/null; pactl set-source-volume alsa_input.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.mono-fallback 100% 2>/dev/null
pactl set-sink-mute alsa_output.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.analog-stereo 0 2>/dev/null; pactl set-sink-volume alsa_output.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.analog-stereo 95% 2>/dev/null
PYTHONUNBUFFERED=1 ros2 launch largemodel largemodel_control.launch.py text_chat_mode:=false
