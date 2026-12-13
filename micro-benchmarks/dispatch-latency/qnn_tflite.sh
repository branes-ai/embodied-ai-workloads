#!/bin/sh
# dispatch-latency, Qualcomm Hexagon NPU: TFLite's benchmark_model with Qualcomm's
# QNN TFLite delegate on the HTP backend, over the models of tflite_models.py.
#
#   qnn_tflite.sh MODELDIR [BENCHMARK_MODEL [DELEGATE]]
#
# BENCHMARK_MODEL defaults to benchmark_model on the PATH, and DELEGATE to
# /usr/lib/libQnnTFLiteDelegate.so. Set DL_LOADER to run benchmark_model under
# another dynamic loader and library path, as "LOADER LIBDIR", for a binary built
# against a newer C library than the machine's (micro-benchmarks/dispatch-latency
# says how the Ventuno Q ran the IQ-8275's). benchmark_model reports the mean, the
# minimum and the standard deviation of its runs, not percentiles.
set -e
DIR=${1:?usage: qnn_tflite.sh MODELDIR [BENCHMARK_MODEL [DELEGATE]]}
BM=${2:-benchmark_model}
DELEGATE=${3:-/usr/lib/libQnnTFLiteDelegate.so}
run() {  # model runs
  if [ -n "$DL_LOADER" ]; then
    set -- "$1" "$2" $DL_LOADER
    "$3" --library-path "$4" "$BM" --graph="$DIR/$1" --external_delegate_path="$DELEGATE" \
      --external_delegate_options="backend_type:htp" --num_runs="$2" --warmup_runs=50 2>&1
  else
    "$BM" --graph="$DIR/$1" --external_delegate_path="$DELEGATE" \
      --external_delegate_options="backend_type:htp" --num_runs="$2" --warmup_runs=50 2>&1
  fi
}
# The last "count=" line is the timed runs: avg, min and std in microseconds.
stat() { grep "count=" | tail -1 | sed -E 's/.*min=([0-9.]+).*avg=([0-9.]+) std=([0-9.]+).*/\2 \1 \3/'; }
one=$(run add1.tflite 2000) || { echo "$one" >&2; echo "dispatch-latency: benchmark_model failed on add1.tflite" >&2; exit 1; }
echo "$one" | grep -q "completely executed by the delegate" || {
  echo "$one" | grep -E "ERROR|<E>" | head -5 >&2
  echo "dispatch-latency: the delegate did not take the whole graph: not measured on the NPU" >&2
  exit 1
}
many=$(run addN.tflite 300) || { echo "$many" >&2; echo "dispatch-latency: benchmark_model failed on addN.tflite" >&2; exit 1; }
echo "$many" | grep -q "completely executed by the delegate" || { echo "dispatch-latency: chain not delegated" >&2; exit 1; }
set -- $(echo "$one" | stat) $(echo "$many" | stat)
# The chain's op count, written by tflite_models.py beside the model.
N=$(cat "$DIR/addN.ops" 2>/dev/null) || N=
case "$N" in ''|*[!0-9]*) echo "dispatch-latency: no op count in $DIR/addN.ops (rerun tflite_models.py)" >&2; exit 1 ;; esac
[ "$N" -ge 2 ] || { echo "dispatch-latency: addN.ops says $N ops; need at least 2" >&2; exit 1; }
echo "api: QNN TFLite delegate, HTP backend"
echo "device: $(cat /sys/devices/soc0/machine 2>/dev/null || uname -n), QNN $(strings /usr/lib/libQnnHtp.so | grep -m1 -E '^v2\.[0-9]+\.[0-9]+')"
echo "operation: one float32 add of 16 elements; a chain of $N ops (add, multiply) for the per-op cost"
printf "  %-44s mean %9.2f us   min %9.2f   std %9.2f\n" "round trip: one invocation, one add" "$1" "$2" "$3"
printf "  %-44s mean %9.2f us   min %9.2f   std %9.2f\n" "one invocation, chain of $N ops" "$4" "$5" "$6"
awk -v a="$1" -v b="$4" -v n="$N" 'BEGIN { printf "  %-44s        %9.3f us\n", "chained: per op, (chain - one) / (ops - 1)", (b - a) / (n - 1) }'
