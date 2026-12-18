#!/bin/bash
# Run a command on one shared card under hard bounds, and report its peak memory on the card.
#
#   bounded_gpu_run.sh <card> <own cap MiB> <card min free MiB> <time limit s> <log file> -- <command...>
#
# The command sees that card only (CUDA_VISIBLE_DEVICES, PCI order, no JAX preallocation). Once a second its
# process session is checked against nvidia-smi; it is killed (TERM, then KILL) when one of its processes holds
# memory on another card, when its own memory on the card passes the cap, when the card's free memory falls
# under the minimum (whoever takes it), or at the time limit.
set -u
card=$1; cap=$2; min_free=$3; limit=$4; log=$5; shift 6
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$card")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$card XLA_PYTHON_CLIENT_PREALLOCATE=false

setsid "$@" > "$log" 2>&1 &
pid=$!  # setsid: leader of its own session and process group
peak=0; reason=""; start=$SECONDS
while kill -0 "$pid" 2>/dev/null; do
    mine=" $(pgrep -s "$pid" | tr '\n' ' ')"
    own=0
    while IFS=', ' read -r app_uuid app_pid app_mem; do
        case "$mine" in
            *" $app_pid "*)
                [ "$app_uuid" != "$uuid" ] && reason="process $app_pid holds memory on another card ($app_uuid)"
                own=$((own + app_mem)) ;;
        esac
    done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$card")
    [ "$own" -gt "$peak" ] && peak=$own
    [ "$own" -gt "$cap" ] && reason="own memory ${own} MiB above the cap of ${cap} MiB"
    [ "$free" -lt "$min_free" ] && reason="free memory of card $card at ${free} MiB, under ${min_free} MiB (own: ${own} MiB)"
    [ $((SECONDS - start)) -gt "$limit" ] && reason="time limit of ${limit} s"
    if [ -n "$reason" ]; then
        kill -TERM -- "-$pid" 2>/dev/null; sleep 5; kill -KILL -- "-$pid" 2>/dev/null
        break
    fi
    sleep 1
done
wait "$pid"; code=$?
echo "bounded_gpu_run: exit=$code peak_own_MiB=$peak elapsed_s=$((SECONDS - start))${reason:+ KILLED: $reason}" | tee -a "$log"
exit $code
