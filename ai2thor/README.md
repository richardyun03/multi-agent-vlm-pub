## On login node
module load conda/Python-ML-2025b-pytorch

pip install --user ai2thor

python aithor_test.py ## In order to get simulator setup (needs network connection)


## On compute node
python ai2thor_test.py ## again to run experiment
