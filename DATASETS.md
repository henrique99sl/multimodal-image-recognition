# Public datasets

The pipeline **does not store or redistribute** the images. It reads each one through the
[Hugging Face dataset viewer API](https://huggingface.co/docs/dataset-viewer),
analyzes it in a temporary file and keeps only the reference
(`hf:<dataset>/<config>/<split>/<row>`) and the link to the image page.

Even so, check the license on each dataset page before publishing results or
using the project commercially.

| Preset | Dataset | Image type | License (check the page) |
|---|---|---|---|
| `coco` | [rafaelpadilla/coco2017](https://huggingface.co/datasets/rafaelpadilla/coco2017) | Everyday object photos | Annotations CC BY 4.0. The images come from Flickr, each with its own license |
| `cord` | [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | Documents (receipts) | CC BY 4.0 |
| `ai2d` | [lmms-lab-encoder/ai2d](https://huggingface.co/datasets/lmms-lab-encoder/ai2d) | Science diagrams | See the dataset page (AI2D, Allen Institute for AI) |
| `websight` | [HuggingFaceM4/WebSight](https://huggingface.co/datasets/HuggingFaceM4/WebSight) | Web page screenshots (synthetic) | CC BY 4.0 |

The dataset labels (for example, the COCO object categories) are kept in
`images.source_metadata`. They will be the ground truth in Phase 4 (evaluation).

## Reference knowledge base (Phase 3)

`app/catalog.py` lists the datasets indexed as labeled references. Only training splits are indexed.

| Key | Dataset | Labels | License |
|---|---|---|---|
| `coco` | [rafaelpadilla/coco2017](https://huggingface.co/datasets/rafaelpadilla/coco2017) | 80+ objects | See above |
| `sun397` | [tanganke/sun397](https://huggingface.co/datasets/tanganke/sun397) | 397 scenes | Check the page |
| `food101` | [ethz/food101](https://huggingface.co/datasets/ethz/food101) | 101 dishes | Check the page |
| `caltech101` | [flwrlabs/caltech101](https://huggingface.co/datasets/flwrlabs/caltech101) | 101 objects | Check the page |
| `cars` | [tanganke/stanford_cars](https://huggingface.co/datasets/tanganke/stanford_cars) | 196 car models | Check the page |
| `aircraft` | [Multimodal-Fatima/FGVC_Aircraft_train](https://huggingface.co/datasets/Multimodal-Fatima/FGVC_Aircraft_train) | Aircraft families | Check the page |
| `pets` | [timm/oxford-iiit-pet](https://huggingface.co/datasets/timm/oxford-iiit-pet) | 37 breeds | Check the page |
| `birds` | [bentrevett/caltech-ucsd-birds-200-2011](https://huggingface.co/datasets/bentrevett/caltech-ucsd-birds-200-2011) | 200 bird species | Check the page |
| `animals` | [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10) | 10 animals | Check the page |
| `flowers` | [Multimodal-Fatima/OxfordFlowers_train](https://huggingface.co/datasets/Multimodal-Fatima/OxfordFlowers_train) | 102 flowers | Check the page |
| `aerial` | [tanganke/resisc45](https://huggingface.co/datasets/tanganke/resisc45) | 45 kinds of aerial view | Check the page |
| `art` | [huggan/wikiart](https://huggingface.co/datasets/huggan/wikiart) | Painting genres | Check the page. Some works are copyrighted |
| `hand_tools` | [ABC-iRobotics/Hand_Tools](https://huggingface.co/datasets/ABC-iRobotics/Hand_Tools) | Hand tools | MIT |
| `cord` | [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | Receipt | CC BY 4.0 |
| `chartqa` | [HuggingFaceM4/ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) | Chart | Check the page |
| `websight` | [HuggingFaceM4/WebSight](https://huggingface.co/datasets/HuggingFaceM4/WebSight) | Web page screenshot | CC BY 4.0 |

Several of these datasets are distributed for research only, and some pages state no license. The public
site is a non-commercial demonstration: it publishes numeric descriptors, labels and links, never images,
and it lists its sources. Do not use it commercially without checking each license.

## Using another dataset

Any public dataset with the dataset viewer enabled works:

```bash
python -m app.cli run-hf --dataset user/dataset-name --limit 20
```

For electronic components and equipment, search
[huggingface.co/datasets](https://huggingface.co/datasets?modality=modality:image)
for terms such as `electronic components`, `pcb` or `industrial equipment`. Check
that the page shows the **Dataset viewer** tab and try it first with `--limit 5`.
