#!/bin/bash
# Show all pods status across all namespaces
kubectl get pods --all-namespaces -o wide 2>&1
