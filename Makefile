.PHONY: sanity

sanity:
	@if exist .venv\Scripts\python.exe ( \
		.venv\Scripts\python.exe -m app.cli sanity --output artifacts/sanity_output.json \
	) else ( \
		python -m app.cli sanity --output artifacts/sanity_output.json \
	)
