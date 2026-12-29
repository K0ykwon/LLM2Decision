# Share a decision model

Save and reopen locally with the same API used for conversion. Keep the entire directory together.

```python
from llm2decision import DecisionModel, convert

with convert(model, tokenizer) as decision:
    decision.save_pretrained("compact")
with DecisionModel.from_pretrained("compact") as local:
    print(local.rank("Which city is in Japan?", ["Tokyo", "Lima", "Rome"]))
```

## Hugging Face Hub

Install the conversion extra and sign in to the Hugging Face Hub with a write-capable account. Check the terms of the original weights and tokenizer before publishing a derivative. Create a **new** repository for the export. The default visibility is private.

```python
from llm2decision import DecisionModel

with DecisionModel.from_pretrained("compact") as model:
    commit = model.push_to_hub("your-account/decision-demo")

loaded = DecisionModel.from_hub("your-account/decision-demo", revision=commit.oid)
print(loaded.choose("Which city is in Japan?", ["Tokyo", "Lima", "Rome"]))
```

`from_pretrained("namespace/repo")` also resolves a Hub ID when there is no local directory by that name. Use `Path` or a leading `./` to require a local path. To reopen a cached snapshot offline, pass `local_files_only=True` and use its commit hash as the revision.

```bash
llm2decision push compact your-account/decision-demo
llm2decision rank your-account/decision-demo 'Which city is in Japan?' Tokyo Lima Rome
```

Use `private=False` or `--public` to opt in to public visibility. The uploader sends the model data, tokenizer, decision policy and a generated model card. It omits the reference backend's Python scripts. The installed package supplies the inference code. This is a custom checkpoint format. Load it with `DecisionModel`. A text-generation pipeline expects an LM head, which the export removes.

The original Hub repository and a reference CPU export use different layouts. To turn a causal LM into a decision model, call `convert`. Use `from_hub` for an already converted checkpoint.
