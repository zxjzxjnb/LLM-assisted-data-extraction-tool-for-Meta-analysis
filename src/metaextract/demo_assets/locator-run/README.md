# One metric, one paper, one locator call

The [task](metric.yaml) asked for carbon concentration in the light particulate organic matter fraction. The domain was soil science. We supplied no aliases, page hints, table labels, reference values or selected rows. The normal locator instructions ask the model to identify relevant blocks and leave group assignment and numeric extraction to the reviewer.

| Run artifact | What to inspect |
| --- | --- |
| [Source PDF](../Malawi.pdf) and [block index](blocks.json.gz) | All 13 pages. The saved parser output gives each of the 278 text blocks an ID, page and coordinates. |
| [Request](request.json) | The JSON body passed to the provider client, including the instructions, numbered text excerpts and response schema. |
| [Response](response.json) | The returned assistant message content, saved without edits. Its two regions refer to `p9.b11` and `p10.b15`. |
| [Run receipt](receipt.json) | Model, UTC timestamps, usage and SHA-256 hashes for the source, request file and returned content. One call to `deepseek-flash`, about 6.8 seconds, 15,578 input tokens and 1,299 output tokens. |

The [offline demo](../../../../README.md#try-the-offline-demo) reads the saved reply and uses the online locator’s resolver to map its valid block IDs back to the original page geometry. The bundled block index preserves the IDs assigned by the parser during the run. In the original PDF, Table 2 compares tillage and soil-depth effects, while Table 3 reports the tillage means by depth. The reviewer chooses the comparison after checking its headers. The model returned no sample size. The cockpit also has a separate rule-based sample-size finder. Its suggestions were left out of this means-only review. See the [source and license](../SOURCE.md).

## Run a fresh locator call

From a checkout, install the package and set `DEEPSEEK_API_KEY` in your environment. The following sends text from the bundled paper to DeepSeek and may incur an API charge.

```bash
python -m pip install -e ".[app]"
run=src/metaextract/demo_assets/locator-run
mkdir -p data/sample_papers
cp src/metaextract/demo_assets/Malawi.pdf data/sample_papers/Malawi.pdf
METAEXTRACT_TASKPACK="$run/metric.yaml" python scripts/prepare_paper.py Malawi \
  --profiles "$run/profile.yaml" --profile deepseek --context full
python -m streamlit run app/cockpit.py
```

Select **Malawi** to inspect the newly generated candidates. These commands write the fresh locator cache under `data/cache`. Repeated calls can return different candidates, and a different PDF parser version can assign different block IDs. No rerun is needed to view the recorded example.
