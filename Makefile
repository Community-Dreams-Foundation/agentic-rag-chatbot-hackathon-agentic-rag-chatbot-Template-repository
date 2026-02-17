.PHONY: sanity

sanity:
	python -m app.cli sanity --output artifacts/sanity_output.json
