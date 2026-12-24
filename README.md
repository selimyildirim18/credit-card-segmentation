# Credit Card Customer Segmentation

This project groups credit card customers by balance, purchases and credit limit using K-Means clustering. A Streamlit app assigns a segment and compares customers with cluster averages.

## Dataset

`CC GENERAL.csv` credit card usage data (not included).

## Results

K-Means with 5 customer segments, silhouette score 0.47.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Live demo: https://huggingface.co/spaces/selimyildirim18/Credit-Card-Segmentation
