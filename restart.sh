#!/bin/bash
cd /home/user/huang/向量检索API
pkill -f policy_api.py
sleep 1
nohup /home/user/anaconda3/envs/wlaq/bin/python policy_api.py > api.log 2>&1 &

