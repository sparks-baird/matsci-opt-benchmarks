#!/bin/bash
# Run the optimizer comparison (optimizer_benchmark.py) on BYU ORC from a login node.
#
#   bash optimizer_benchmark_orc.sh setup            # build the four containers (once)
#   bash optimizer_benchmark_orc.sh export           # surrogate forests -> .npy (Slurm job)
#   bash optimizer_benchmark_orc.sh manifest PHASE   # timing | full | crabnet | crabnet_full
#                                                    # | mfmo_timing | mfmo_full
#   bash optimizer_benchmark_orc.sh submit           # submit every task with work left
#   bash optimizer_benchmark_orc.sh watch            # submit every 5 min until done (detached)
#   bash optimizer_benchmark_orc.sh status           # queue, campaigns done, orcquota
#   bash optimizer_benchmark_orc.sh collect          # tables and figures
#   bash optimizer_benchmark_orc.sh collect_mfmo     # the same for the MFMO tests
#   bash optimizer_benchmark_orc.sh pack             # all logs in one .tar.gz
#
# A task stops itself before its time limit; the next submit sends it again and it
# resumes from its log. submit is safe to repeat and catches everything else
# (preempted, held and cancelled tasks, failures): it cancels tasks that Slurm
# requeued and held, and sends every task that has unfinished campaigns and is not
# pending or running. watch runs submit every 5 minutes until every campaign is done.
# Settings: BENCH_DIR (default ~/matsci_runs/optimizer_benchmark), QOS (standby),
# TIME (00:59:00), MEM (6G), MAX_QUEUED (800 array tasks), THROTTLE (running at once),
# EXCLUDE (nodes to avoid; on 29 Dec 2026 every launch on cs-1-1 failed with "user env
# retrieval failed"), SIF (the container in env/ that runs the optimizers, main.sif;
# main_optuna.sif adds Optuna for the multi-fidelity and multi-objective tests), CPUS
# (cores per task, 1; the BoFire campaigns of those tests use them for torch).
#
# Containers keep the file count low (home is near its 2M-file limit): main.sif has
# the optimizers (Python 3.12), olympus.sif has Olympus and TensorFlow 1.15
# (Python 3.7), export.sif has scikit-learn 1.0.2 to read the particle-packing pickle
# and export14.sif has scikit-learn 1.4.1.post1 for the v2 CrabNet pickle.

set -eo pipefail

ACTION="$1"
CODE="${CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export BENCH_DIR="${BENCH_DIR:-$HOME/matsci_runs/optimizer_benchmark}"
ENV="$BENCH_DIR/env"
SIF="${SIF:-main.sif}"
QOS="${QOS:-standby}"
TIME="${TIME:-00:59:00}"
MEM="${MEM:-6G}"
MAX_QUEUED="${MAX_QUEUED:-800}"
CPUS="${CPUS:-1}"
# job name per study folder: optbench for optimizer_benchmark, optbench_mfmo for
# optimizer_benchmark_mfmo, so that submit only counts and cancels its own tasks
STUDY="$(basename "$BENCH_DIR")"
JOB="optbench${STUDY#optimizer_benchmark}"
module load apptainer/1.2
mkdir -p "$BENCH_DIR/logs" "$BENCH_DIR/results" "$ENV"
py() { apptainer exec "$ENV/$SIF" python "$CODE/optimizer_benchmark.py" "$@"; }

case "$ACTION" in
setup)
    # login nodes have internet access; ORC allows only root-mapped fakeroot builds
    TMP="${TMPDIR:-/tmp}/optbench_build"
    mkdir -p "$TMP"
    cat > "$TMP/main.def" <<'EOF'
Bootstrap: docker
From: python:3.12-slim

%post
    export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
    pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
    pip install "ax-platform==1.3.1" "botorch[fully_bayesian]==0.18.1" "bofire[optimization]==0.5.0" \
        "pymoo==0.6.2" matplotlib joblib pyarrow

%environment
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
EOF
    cat > "$TMP/olympus.def" <<'EOF'
Bootstrap: docker
From: python:3.7-slim

%post
    export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
    pip install "numpy==1.18.5" "tensorflow==1.15.5" "tensorflow-probability==0.8.0" "protobuf==3.20.3" \
        "pandas==1.3.5" "scipy==1.5.4" "scikit-learn==0.24.2" "matplotlib==3.3.4" "seaborn==0.11.2" \
        "sqlalchemy==1.3.24" pyyaml "silence-tensorflow==1.1.1" "cloudpickle==1.1.1" pkginfo
    mkdir -p /opt/olympus
    python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/aspuru-guzik-group/olympus/archive/440b6b58ebfcaa2391cff7e94b570fb4fda98d68.tar.gz', '/tmp/olympus.tar.gz')"
    tar -xzf /tmp/olympus.tar.gz -C /opt/olympus --strip-components=1 && rm /tmp/olympus.tar.gz
    mkdir -p /opt/olympus/src/olympus/.scratch

%environment
    export PYTHONPATH=/opt/olympus/src TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
EOF
    cat > "$TMP/export.def" <<'EOF'
Bootstrap: docker
From: python:3.10-slim

%post
    export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
    pip install "scikit-learn==1.0.2" "numpy==1.23.5" "scipy==1.9.3" "joblib==1.2.0" "pandas==1.5.3"

%environment
    export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
EOF
    cat > "$TMP/export14.def" <<'EOF'
Bootstrap: docker
From: python:3.12-slim

%post
    export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
    pip install "scikit-learn==1.4.1.post1" "numpy==1.26.4" "scipy==1.13.1" "joblib==1.4.2" "pandas==2.2.3"

%environment
    export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
EOF
    for e in main olympus export export14; do
        [ -f "$ENV/$e.sif" ] && { echo "$e.sif exists; delete it to rebuild"; continue; }
        mkdir -p "$TMP/cache_$e" "$TMP/tmp_$e"
        APPTAINER_CACHEDIR="$TMP/cache_$e" APPTAINER_TMPDIR="$TMP/tmp_$e" \
            apptainer build --ignore-subuid --fakeroot "$TMP/$e.sif" "$TMP/$e.def"
        cp "$TMP/$e.sif" "$ENV/$e.sif"
    done
    # particle-packing surrogate (Zenodo 7696165, 4.0 GB; scikit-learn 1.0.1 pickle)
    mkdir -p "$BENCH_DIR/particle_packing"
    [ -f "$BENCH_DIR/particle_packing/surrogate_models.pkl" ] || curl -sSL \
        -o "$BENCH_DIR/particle_packing/surrogate_models.pkl" \
        https://zenodo.org/api/records/7696165/files/surrogate_models.pkl/content
    ;;
export)
    # PP: the fba forest of the particle-packing surrogate. CRABNET_PKL (optional):
    # the v2 CrabNet surrogate pickle (~/crabnet_rerun/surrogates_v2/rf/mae.pkl, read
    # with export14.sif) and its key (default mae; a bare estimator is used as is)
    sbatch --job-name=optbench-export --qos="${QOS_EXPORT:-test}" --time=01:00:00 --mem=96G \
        --output="$BENCH_DIR/logs/export_%j.log" <<EOF
#!/bin/bash
module load apptainer/1.2
apptainer exec "$ENV/export.sif" python "$CODE/optimizer_benchmark.py" export \
    "$BENCH_DIR/particle_packing/surrogate_models.pkl" fba "$BENCH_DIR/forests/particle_packing"
if [ -n "$CRABNET_PKL" ]; then
    apptainer exec "$ENV/${CRABNET_ENV:-export14}.sif" python "$CODE/optimizer_benchmark.py" export \
        "$CRABNET_PKL" "${CRABNET_KEY:-mae}" "$BENCH_DIR/forests/crabnet"
fi
EOF
    ;;
manifest)
    py manifest "$2"
    ;;
submit)
    # one submit at a time (watch and a manual call could otherwise send a task twice)
    exec 9> "$BENCH_DIR/.submit.lock"
    flock -n 9 || { echo "another submit is running"; exit 0; }
    # tasks that Slurm requeued and then held ("user env retrieval failed requeued
    # held", after a preemption or a requeue) do not start again when released, so
    # they are cancelled here and sent again below as new jobs
    held="$(squeue --me -h -n "$JOB" -t PD -o "%i %r" | awk 'tolower($0) ~ /held/ {print $1}' | paste -sd" " -)"
    [ -z "$held" ] || { echo "cancelling $(wc -w <<< "$held") held tasks"; scancel $held; sleep 5; }
    # array task ids of this benchmark that are pending, running or requeued
    queued="$(squeue --me -h -r -n "$JOB" -o "%K" | paste -sd, -)"
    n_queued="$(awk -F, '{print NF}' <<< "$queued")"
    room=$((MAX_QUEUED - n_queued))
    todo=""
    [ "$room" -le 0 ] || todo="$(py todo --exclude "$queued" --limit "$room")"
    if [ -z "$todo" ]; then
        echo "nothing to submit ($n_queued tasks queued)"
        exit 0
    fi
    echo "submitting tasks $todo"
    sbatch --job-name="$JOB" --array="$todo${THROTTLE:+%$THROTTLE}" --qos="$QOS" --time="$TIME" ${EXCLUDE:+--exclude="$EXCLUDE"} \
        --mem="$MEM" --nodes=1 --ntasks=1 --cpus-per-task="$CPUS" --requeue --open-mode=append \
        --output="$BENCH_DIR/logs/task_%a.log" --export=ALL,BENCH_DIR="$BENCH_DIR",CODE="$CODE",ENV="$ENV",SIF="$SIF" <<'EOF'
#!/bin/bash
# One array task: the Olympus bridge in the background, then the worker, which stops
# itself before the time limit (TIME_LIMIT_S) and resumes from its log next time.
module load apptainer/1.2
export TIME_LIMIT_S="${TIME_LIMIT_S:-3240}"
SOCK="/tmp/optbench_${SLURM_JOB_ID}.sock"
apptainer exec "$ENV/olympus.sif" python "$CODE/olympus_bridge.py" "$SOCK" > /dev/null 2>&1 &
BRIDGE=$!
for i in $(seq 180); do [ -S "$SOCK" ] && break; sleep 1; done
echo "task $SLURM_ARRAY_TASK_ID job $SLURM_JOB_ID on $(hostname) at $(date -u +%FT%TZ)"
OLYMPUS_SOCKET="$SOCK" apptainer exec "$ENV/${SIF:-main.sif}" python "$CODE/optimizer_benchmark.py" \
    worker "$SLURM_ARRAY_TASK_ID" > "$SOCK.out" 2>&1
rc=$?
grep -v -i "warn" "$SOCK.out" | grep -v "^\[INFO" | tail -n 200
kill "$BRIDGE" 2>/dev/null || true
rm -f "$SOCK" "$SOCK.out"
# exit code 3: the worker paused before the time limit with campaigns left; the next
# submit (watch runs it every 5 minutes) sends the task again and it resumes from its
# log. (Tasks requeued with scontrol requeue were often held by Slurm on ORC.)
[ "$rc" = 3 ] && echo "paused at $(date -u +%FT%TZ); submit sends it again"
exit 0
EOF
    ;;
watch)
    # on a login node, detached: submit every 5 minutes until every campaign is done
    # (at most HOURS, default 24), one line per round in logs/watch.log
    #   setsid nohup bash -l optimizer_benchmark_orc.sh watch > /dev/null 2>&1 < /dev/null &
    for i in $(seq $((${HOURS:-24} * 12))); do
        sleep 300
        line="$(bash "$CODE/optimizer_benchmark_orc.sh" submit 2>&1 | awk '!/gocrypt/' | tail -n 2 | cut -c1-200 | paste -sd" " -)" || true
        done_line="$(py status 2>&1 | tail -n 1)" || true
        echo "$(date -u +%FT%TZ) $line | $done_line" >> "$BENCH_DIR/logs/watch.log"
        case "$done_line" in *" of "*) n="${done_line%% of *}"; rest="${done_line#* of }"; [ "$n" = "${rest%% *}" ] && break ;; esac
    done
    ;;
status)
    squeue --me -n "$JOB" -h -o "%T" | sort | uniq -c
    py status
    orcquota 2>/dev/null | grep -A6 "USER HOME" | grep -E "File Usage|Block Usage" || true
    ;;
pack)
    # every log in one archive (home is near its file limit); the loose copies are left
    # in place: remove results/ and logs/ only after checking the archive
    ARCHIVE="$BENCH_DIR/${STUDY}_logs_$(date -u +%Y%m%d).tar.gz"
    tar czf "$ARCHIVE" -C "$BENCH_DIR" results logs manifest.json timing.json $(cd "$BENCH_DIR" && ls budget.json 2> /dev/null)
    echo "$(tar tzf "$ARCHIVE" | wc -l) entries, $(du -h "$ARCHIVE" | cut -f1)"
    ;;
collect|collect_mfmo)
    # CRABNET_DATA: the v2 data (adds the surrogate at the deposited sets as a reference)
    export CRABNET_DATA="${CRABNET_DATA:-$HOME/crabnet_rerun/zenodo_v2/crabnet_hyperparameter_v2.parquet}"
    py "$ACTION" "${2:-$BENCH_DIR/collected}"
    ;;
*)
    echo "usage: bash optimizer_benchmark_orc.sh {setup|export|manifest|submit|watch|status|collect|collect_mfmo|pack}" >&2
    exit 2
    ;;
esac
