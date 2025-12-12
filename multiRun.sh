#!/bin/bash
#SBATCH --job-name=heatScaling
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --partition=general
#SBATCH --time=00:30:00
#SBATCH --output=outputScaling.txt
#SBATCH --error=errorScaling.txt


module purge
module load openmpi/4.1.7-cuda-6zaq
source ~/mpi_venv/bin/activate
cd $SLURM_SUBMIT_DIR

echo "=== Strong/Weak Scaling Test ==="
echo "Node list: $SLURM_NODELIST"
echo "--------------------------------"

####################
# 1 MPI RANK
####################
echo ""
echo "==== RUNNING WITH 1 MPI RANK ===="
srun -n 1 python heatParallel.py

####################
# 2 MPI RANKS
####################
echo ""
echo "==== RUNNING WITH 2 MPI RANKS ===="
srun -n 2 python heatParallel.py

####################
# 4 MPI RANKS
####################
echo ""
echo "==== RUNNING WITH 4 MPI RANKS ===="
srun -n 4 python heatParallel.py

####################
# 8 MPI RANKS
####################
echo ""
echo "==== RUNNING WITH 8 MPI RANKS ===="
srun -n 8 python heatParallel.py

echo ""
echo "=== ALL RUNS COMPLETE ==="
