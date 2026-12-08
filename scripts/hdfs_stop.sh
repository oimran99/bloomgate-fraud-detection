#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
hdfs --daemon stop datanode || true
hdfs --daemon stop namenode || true
