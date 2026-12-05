# Weather Detector

Weather Detector is an AIML project that classifies visible weather in photographs and camera frames, then presents location-based weather information in the same browser dashboard. The application combines a compact image classifier, a specialist for clear/cloud distinctions, a Python inference service and an interactive frontend.

**Demo address — [weather-detector.cloud.run](https://weather-detector.cloud.run)**

This public repository documents the project, its evaluation and the algorithms at a high level. The application source, trained model artefacts and deployment configuration are maintained privately.

The results and release checks below were recorded on **1 November 2026**. They describe that evaluated release and its fixed comparison dataset. Demo availability and weather readings can change over time.

## Application features

- **Sky Vision** accepts a photo or a camera frame and displays the leading weather label, its model probability and ranked predictions.
- **Camera scanning** supports individual captures and timed scans, with pause, resume and stop controls. Each scan waits for the preceding prediction request to finish.
- **Weather overview** displays temperature, relative humidity, wind and surface pressure for a selected location. City search helps select the intended place.
- **Hourly details** provide a forecast timeline, a time selector and metric-specific information such as wind gusts or dew point. The interface supports Celsius and Fahrenheit.
- **Detection History** keeps observation metadata in browser storage, with search, filters, pagination, CSV/JSON export and a clear-history undo action.
- **Model Intelligence** presents benchmark accuracy, per-class precision/recall/F1, a confusion matrix and specialist training/validation curves.
- **Optional sound** provides interaction and detection cues, with volume controls and an ambient rain option.

The weather feed refreshes every five minutes and supports manual refresh. Image classification describes visual evidence in the submitted scene. Open-Meteo supplies current and hourly weather estimates using the selected coordinates. [Open-Meteo documentation](https://open-meteo.com/en/docs)

## System architecture

The browser handles image capture, interface updates, chart controls and local observation history. A Flask service validates images, loads the trained models, runs inference and requests location/weather data. Gunicorn serves the Python application in a Google Cloud Run container.

The training workflow uses TensorFlow/Keras. The deployed release uses float32 LiteRT models. Pillow handles orientation correction, RGB conversion and resizing. NumPy supports probability processing, and scikit-learn supplies evaluation measures. HTML, CSS and JavaScript implement the dashboard.

The image path and weather path meet in the interface. A prediction uses image pixels. A forecast request uses a location and time. The user can inspect both outputs and their sources together.

## Image classification approach

### Parent classifier

The parent model is a MobileNetV2 CNN initialised with ImageNet weights. It takes a **160 × 160 RGB image** and predicts all **16 weather classes**. The recorded run trained its classifier head for 12 epochs with the backbone frozen, then fine-tuned part of the backbone for eight epochs at a lower learning rate. Batch-normalisation layers stayed frozen during fine-tuning. Normalisation is embedded in the model, which receives RGB values in the range 0–255. [MobileNetV2 paper](https://arxiv.org/abs/1801.04381), [TensorFlow transfer-learning guide](https://www.tensorflow.org/tutorials/images/transfer_learning)

### Clear/cloud specialist

The specialist uses **256 × 256 RGB images** and predicts five classes. It combines features pooled over the full image feature map with features from the upper region, where sky evidence often appears in driving scenes. This upper-region pooling is a spatial heuristic.

The specialist started independently from ImageNet weights. It used **2,187 fit images and 438 validation images**, drawn from the existing development partition with driving source groups kept separate. Its schedule comprised five frozen-backbone epochs and ten fine-tuning epochs. Checkpoint selection used minimum validation cross-entropy. Specialist-only validation selected a probability temperature of **1.25**. The parent/specialist handoff weight was fixed before benchmark evaluation.

### Supported labels

The eleven original categories are **dew, fog/smog, frost, glaze, hail, lightning, rain, rainbow, rime, sandstorm and snow**. The five additional categories are **clear dawn/dusk, clear daytime, clear night, overcast and partly cloudy**.

These labels represent different types of visual evidence, including cloud cover, precipitation, visibility, surface deposits and atmospheric features. An image can contain more than one condition, while the evaluation assigns one reference class to each image.

## High-level inference pseudocode

The selection rule preserves the parent's entire probability vector whenever an original weather category ranks first. When a clear/cloud category ranks first, the specialist redistributes the probability mass assigned to the five target categories. The remaining eleven probabilities retain their parent values.

```text
FUNCTION analyse_weather_image(upload):
    validate upload size, image dimensions and image decoding
    original_rgb = correct_orientation_and_convert_to_rgb(upload)

    parent_input = resize(original_rgb, 160 by 160)
    parent_probabilities = parent_model(parent_input)
    parent_top_class = highest_probability_class(parent_probabilities)

    IF parent_top_class belongs to the eleven original categories:
        final_probabilities = copy(parent_probabilities)
    ELSE:
        specialist_input = resize(original_rgb, 256 by 256)
        specialist_probabilities = clear_cloud_specialist(specialist_input)
        specialist_probabilities = apply_selected_temperature(
            specialist_probabilities
        )

        target_mass = sum of parent probabilities for five target classes
        final_probabilities = copy(parent_probabilities)

        FOR each target class:
            final_probabilities[target class] =
                target_mass * specialist_probabilities[target class]

    check that probabilities are finite and sum to one
    RETURN leading class, ranked probabilities, timestamp and inference time
```

Both models receive independent resizes of the original RGB image. The specialist therefore receives the available detail at its own input resolution. A previously correct parent prediction for an original category follows the first branch and keeps its full prediction vector. The benchmark verified that the release lost **zero previously correct predictions** on the original-photo comparison cohort.

## Forecast data flow pseudocode

```text
FUNCTION show_location_weather(city_query):
    validate the location query
    candidates = request matching places from the geocoding service
    selected_place = user selects a candidate

    validate selected latitude and longitude
    forecast = request current and hourly values from the weather service

    IF the request succeeds:
        display readings with location, units and update time
        populate hourly metric details
    ELSE:
        display the weather service error state

    refresh on user request and on the scheduled interval
```

The weather request does not invoke the image classifier. Forecast values depend on the selected coordinates and provider output. The camera supplies images for visual classification.

## Data preparation and split

The combined project collection contains **12,022 unique photographs**. The requested **70/30** allocation produced **8,415 development images and 3,607 comparison images**, with rounding to whole images.

| Source cohort | Development | Comparison | Total |
| --- | ---: | ---: | ---: |
| Weather Image Recognition | 4,670 | 2,002 | 6,672 |
| BDD100K-derived collection | 3,745 | 1,605 | 5,350 |
| **Combined** | **8,415** | **3,607** | **12,022** |

Preparation validated image decoding and dimensions, corrected orientation, converted images to RGB and checked normalised thumbnail hashes for duplicates. The original weather comparison split stayed fixed. BDD100K source-video prefixes kept related frames in the same development or comparison partition.

The driving collection maps `rainy` to `rain`, `snowy` to `snow`, and `foggy` to `fogsmog`. Its five clear/cloud classes add the new labels. The specialist's 2,625-image development pool is a subset of the 8,415 development images. Its 438 internal validation images add no images to the comparison set.

## Recorded benchmark results

Both versions were evaluated on the **same fixed comparison images**. The clear/cloud cohort is contained within the driving cohort and contributes once to the overall total.

| Comparison cohort | Images | Parent accuracy | Refined accuracy | Change |
| --- | ---: | ---: | ---: | ---: |
| All supported classes | 3,607 | 72.36% | **74.49%** | +2.13 percentage points |
| Original weather photos | 2,002 | 85.41% | **85.46%** | +0.05 percentage points |
| Driving-scene photos | 1,605 | 56.07% | **60.81%** | +4.74 percentage points |
| Five clear/cloud classes | 1,125 | 60.71% | **67.20%** | +6.49 percentage points |

Overall correct predictions increased from **2,610 to 2,687**, a net gain of 77 images. Overall macro F1 increased from approximately **0.747 to 0.767**. All 1,710 previously correct original-photo predictions stayed correct, and the final count on that cohort reached 1,711.

Clear-versus-cloud boundary errors declined from **243 to 157**. These counts include clear images assigned a cloudy label and cloudy images assigned a clear label. They exclude confusions within the three clear classes or within the two cloudy classes.

| Target class | Comparison images | Parent recall | Refined recall |
| --- | ---: | ---: | ---: |
| Clear dawn/dusk | 225 | 56.89% | 61.78% |
| Clear daytime | 225 | 51.56% | 55.56% |
| Clear night | 225 | 88.44% | 88.44% |
| Overcast | 225 | 47.11% | 56.00% |
| Partly cloudy | 225 | 59.56% | 74.22% |

The fixed set had already been used to evaluate the earlier release. These before/after results describe the recorded version comparison. A fresh capture set would be needed to estimate performance across new cameras, locations and collection periods.

## Recorded release verification

The **1 November 2026** release record reports the following outcomes.

- **14 Python tests passed**, covering request validation, weather-provider failures, model readiness, probability mapping, data preparation and the specialist's preservation/preprocessing behaviour.
- **Five JavaScript tests passed**, covering observation validation, CSV escaping, combined history filters, hourly data handling and opt-in sound preferences.
- **32 of 32 real-image checks** returned matching top classes between local and hosted inference, sampling two images per supported class.
- The specialist's float32 LiteRT export matched Keras top predictions on **32 checked images**. The largest measured absolute probability difference was approximately **0.0000043**.
- Hosted checks returned successful responses for the homepage, model readiness, metadata and live weather. Served dashboard assets matched the release files.
- Chrome checks covered an image upload and classification, the before/after Model Intelligence display and its validation-chart selector.

Export agreement checks numerical compatibility. Classification accuracy comes from the full comparison benchmark. One recorded custom-URL example returned partly cloudy with an **82.24% model probability** and **28.5 ms server inference time**. That single timing excludes upload, network transfer and browser rendering.

## Observation handling

The Python service processes submitted images in memory. Browser storage retains observation metadata such as labels, scores, timestamps and available location context. The history supports up to 1,000 records. CSV and JSON exports follow the selected view, and CSV output escapes formula-like entries.

The user-selected review threshold flags low-probability observations for inspection. It changes the interface's review state. Temperature, humidity, pressure and wind readings come from the weather provider's location data.

## Research limitations and further evaluation

- **Source differences** affect results. The original-weather and driving cohorts contain different class distributions and viewpoints. Their accuracy gap cannot be attributed to one factor from these measurements alone.
- **Class ambiguity** remains substantial. Overcast and partly cloudy images still overlap visually, and driving images often contain limited sky evidence.
- **Probability calibration** across deployment conditions remains unverified. A high displayed probability can accompany a wrong classification.
- **Known-class assignment** covers the 16 supported labels. Unfamiliar scenes and mixed conditions still receive a label from that set.
- **Duplicate checking** used normalised thumbnail hashes. This procedure does not establish that every near-duplicate or related event was identified.
- **Validation scope** matters. The specialist used group-disjoint internal validation, while the retained parent had previously trained on the whole development pool containing those images.
- **Operational measurements** cover the recorded release checks. Typical and worst-case latency require repeated measurements across image sizes, networks and concurrent traffic.

Further work includes new camera/location benchmarks, review of borderline cloud labels, confidence calibration, an abstention option and repeated latency/usability measurements.

## Data sources and attribution

The original photo collection comes from **J. Bhathena's Weather Image Recognition dataset**. The driving collection derives from **BDD100K** and its weather/time-of-day annotations. The project used a quality-filtered 5,350-image package. The unofficial weather-classification redistribution explains its relationship to the original dataset and carries its source notice. [Weather Image Recognition](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset), [BDD100K weather redistribution](https://huggingface.co/datasets/dronefreak/BDD100K-Weather-Classification)

Credit for BDD100K belongs to Fisher Yu, Haofeng Chen, Xin Wang, Wenqi Xian, Yingying Chen, Fangchen Liu, Vashisht Madhavan and Trevor Darrell, and the contributing research institutions. The project retained the supplied educational/research/not-for-profit usage notice. Dataset licences and attribution requirements apply to any reuse of upstream images and annotations. [BDD100K project](https://www.vis.xyz/bdd100k/), [BDD100K data licence](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst)

## References

1. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” CVPR, 2018. DOI 10.1109/CVPR.2018.00474. [Paper](https://arxiv.org/abs/1801.04381)
2. F. Yu et al., “BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning,” CVPR, 2020. DOI 10.1109/CVPR42600.2020.00271. [Paper](https://arxiv.org/abs/1805.04687)
3. J. Bhathena, “Weather Image Recognition.” [Dataset](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset)
4. Open-Meteo, “Weather Forecast API.” [Documentation](https://open-meteo.com/en/docs)
5. TensorFlow, “Transfer learning and fine-tuning.” [Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)
6. Google AI Edge, “LiteRT.” [Documentation](https://ai.google.dev/edge/litert)

The project-specific counts, model settings, accuracy figures and software checks in this README come from the private release's dataset summaries, evaluation results, training records and deployment verification from 1 November 2026.
