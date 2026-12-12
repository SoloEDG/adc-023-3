.PHONY: check demo demo-episodes bench bench-episodes
check:
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q arl

demo:
	python3 -m arl.cli

demo-episodes:
	python3 -m arl.cli_episodes

bench:
	python3 -m benchmarks.run

bench-episodes:
	python3 -m benchmarks.episodes
