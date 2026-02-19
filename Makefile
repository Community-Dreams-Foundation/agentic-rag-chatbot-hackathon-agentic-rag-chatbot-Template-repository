.PHONY: sanity

sanity:
	@echo "Running sanity check..."
	@python -m src.sanity
	@echo "✅ Sanity check complete. Output: artifacts/sanity_output.json"