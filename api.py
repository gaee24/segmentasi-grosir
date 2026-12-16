"""REST API inferensi. Jalankan: uvicorn api:app --reload  (dokumentasi: /docs)"""
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import segmentation as seg

app = FastAPI(title="API Segmentasi Pelanggan Grosir")
df = seg.load_data()
model = seg.train_final(df)


class Customer(BaseModel):
    Fresh: float = Field(gt=0)
    Milk: float = Field(gt=0)
    Grocery: float = Field(gt=0)
    Frozen: float = Field(gt=0)
    Detergents_Paper: float = Field(gt=0)
    Delicassen: float = Field(gt=0)


@app.get("/")
def root():
    return {"status": "ok", "segmen": list(model.names.values())}


@app.post("/predict")
def predict(c: Customer):
    try:
        res = seg.predict(model, pd.DataFrame([c.model_dump()]))
    except ValueError as e:
        raise HTTPException(422, str(e))
    row = res.iloc[0]
    return {"klaster": int(row["Klaster"]), "segmen": row["Segmen"],
            "rekomendasi": seg.RECOMMENDATION[row["Segmen"]]}
