from experiment.trajectory_cache.builder import main_cli

if __name__ == "__main__":
    main_cli()

'''
python -m experiment.trajectory_cache \
  --config experiment/trajectory_cache/sample_config_bspline_simple.json \
  --job-index 0 \
  --no-subprocess-jobs
'''