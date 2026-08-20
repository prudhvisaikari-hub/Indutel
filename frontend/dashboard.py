import os
import streamlit as st
import requests
import pandas as pd

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="InduIntel", layout="wide")
st.title("InduIntel Product Intelligence")

page = st.sidebar.radio(
    "Navigate",
    [
        "Upload Documents",
        "Product Catalog",
        "Product Detail",
        "Evidence Viewer",
        "Conflict Review",
        "Quality Metrics",
        "Export Center",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("Settings")

# Check if GEMINI_API_KEY is configured
gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key and os.path.exists(".env"):
    with open(".env", "r") as f:
        for line in f:
            if line.startswith("GEMINI_API_KEY="):
                gemini_key = line.split("=", 1)[1].strip()
                break

if gemini_key:
    st.sidebar.success("🟢 API Key Configured (.env)")
    with st.sidebar.expander("Update API Key"):
        new_key = st.text_input("New Gemini API Key", type="password")
        if st.button("Update Key"):
            if new_key:
                try:
                    with open(".env", "r") as f:
                        lines = f.readlines()
                    key_found = False
                    for i, line in enumerate(lines):
                        if line.startswith("GEMINI_API_KEY="):
                            lines[i] = f"GEMINI_API_KEY={new_key}\n"
                            key_found = True
                    if not key_found:
                        lines.append(f"\nGEMINI_API_KEY={new_key}\n")
                    with open(".env", "w") as f:
                        f.writelines(lines)
                    st.success("Updated! Please refresh.")
                except Exception as e:
                    st.error(f"Error: {e}")
else:
    api_key = st.sidebar.text_input("Gemini API Key", type="password")
    if st.sidebar.button("Save API Key"):
        if api_key:
            try:
                with open(".env", "r") as f:
                    lines = f.readlines()
                key_found = False
                for i, line in enumerate(lines):
                    if line.startswith("GEMINI_API_KEY="):
                        lines[i] = f"GEMINI_API_KEY={api_key}\n"
                        key_found = True
                if not key_found:
                    lines.append(f"\nGEMINI_API_KEY={api_key}\n")
                with open(".env", "w") as f:
                    f.writelines(lines)
                st.sidebar.success("API Key saved to .env file!")
            except Exception as e:
                st.sidebar.error(f"Failed to save: {e}")
        else:
            st.sidebar.error("Please enter a valid key.")

# ---------------------------------------------------------------- Upload
if page == "Upload Documents":
    st.header("Upload Documents")

    csv_file = st.file_uploader("Upload product CSV", type=["csv"])
    if csv_file and st.button("Upload & Ingest CSV"):
        upload_resp = requests.post(
            f"{API_BASE}/documents/upload",
            files={"file": (csv_file.name, csv_file.getvalue(), "text/csv")},
        )
        if upload_resp.ok:
            ingest_resp = requests.post(f"{API_BASE}/products/ingest", params={"filename": csv_file.name})
            if ingest_resp.ok:
                st.success(f"Ingested {ingest_resp.json()['count']} products")
            else:
                st.error(ingest_resp.text)
        else:
            st.error(upload_resp.text)

    st.divider()

    zip_file = st.file_uploader("Batch Upload PDFs (ZIP archive)", type=["zip"])
    if zip_file and st.button("Upload & Process ZIP"):
        upload_resp = requests.post(
            f"{API_BASE}/documents/upload-batch",
            files={"file": (zip_file.name, zip_file.getvalue(), "application/zip")},
        )
        if upload_resp.ok:
            results = upload_resp.json()
            st.success(f"Matched {results['matched']} products. Unmatched: {results['unmatched']}. Errors: {results['errors']}")
            if results['unmatched_files']:
                st.warning(f"Unmatched files: {', '.join(results['unmatched_files'][:10])}...")
        else:
            st.error(upload_resp.text)

    st.divider()
    st.subheader("Attach Evidence")
    product_id_for_doc = st.text_input("Attach to product_id")

    col1, col2 = st.columns(2)
    with col1:
        pdf_file = st.file_uploader("Upload a product PDF", type=["pdf"])
        if pdf_file and st.button("Upload & Attach PDF"):
            if not product_id_for_doc:
                st.error("No product_id given")
            else:
                upload_resp = requests.post(
                    f"{API_BASE}/documents/upload",
                    files={"file": (pdf_file.name, pdf_file.getvalue(), "application/pdf")},
                )
                if upload_resp.ok:
                    attach_resp = requests.post(
                        f"{API_BASE}/products/{product_id_for_doc}/attach-document",
                        params={"filename": pdf_file.name},
                    )
                    if attach_resp.ok:
                        st.success(f"Document attached: {attach_resp.json()}")
                    else:
                        st.error(attach_resp.text)
                else:
                    st.error("Upload failed")

    with col2:
        web_url = st.text_input("Or provide a Web URL")
        if web_url and st.button("Fetch & Attach URL"):
            if not product_id_for_doc:
                st.error("No product_id given")
            else:
                attach_resp = requests.post(
                    f"{API_BASE}/products/{product_id_for_doc}/attach-url",
                    json={"url": web_url}
                )
                if attach_resp.ok:
                    st.success(f"URL attached: {attach_resp.json()}")
                else:
                    st.error(attach_resp.text)

# ---------------------------------------------------------------- Catalog
elif page == "Product Catalog":
    st.header("Product Catalog")

    response = requests.get(f"{API_BASE}/products")
    if response.ok:
        products = response.json()["products"]
        if products:
            df = pd.DataFrame([
                {
                    "product_id": p["product_id"],
                    "name": p["product_name"],
                    "brand": p.get("brand"),
                    "completeness": p.get("completeness_score"),
                    "confidence": p.get("confidence_score"),
                    "status": p.get("validation_status"),
                }
                for p in products
            ])
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No products ingested yet. Go to Upload Documents.")

# ---------------------------------------------------------------- Detail
elif page == "Product Detail":
    st.header("Product Detail")
    product_id = st.text_input("Product ID")

    col1, col2, col3 = st.columns(3)
    if col1.button("Enrich Product (Extract)") and product_id:
        result = requests.post(f"{API_BASE}/products/{product_id}/extract")
        st.json(result.json() if result.ok else result.text)

    if col2.button("Run Validation") and product_id:
        result = requests.post(f"{API_BASE}/products/{product_id}/validate")
        st.json(result.json() if result.ok else result.text)

    if col3.button("Load Product") and product_id:
        result = requests.get(f"{API_BASE}/products/{product_id}")
        if result.ok:
            product = result.json()
            st.subheader(product["product_name"])
            st.write(f"Completeness: {product['completeness_score']:.0%}")
            st.write(f"Confidence: {product['confidence_score']:.0%}")
            st.write(f"Status: {product['validation_status']}")

            rows = []
            for name, attribute in product.get("attributes", {}).items():
                rows.append({
                    "attribute": name,
                    "value": attribute.get("value"),
                    "normalized": attribute.get("normalized_value"),
                    "unit": attribute.get("unit"),
                    "confidence": attribute.get("confidence"),
                    "conflict": attribute.get("conflict"),
                })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

            if product.get("warnings"):
                st.warning("\n".join(product["warnings"]))
        else:
            st.error(result.text)

# ---------------------------------------------------------------- Evidence
elif page == "Evidence Viewer":
    st.header("Evidence Viewer")
    product_id = st.text_input("Product ID", key="evidence_pid")

    if st.button("Load Evidence") and product_id:
        result = requests.get(f"{API_BASE}/products/{product_id}/evidence")
        if result.ok:
            evidence_map = result.json()["evidence"]
            for attribute, evidence_list in evidence_map.items():
                if evidence_list:
                    st.subheader(attribute)
                    for item in evidence_list:
                        st.write(f"**{item['source_name']}**, page {item.get('page')}")
                        st.caption(item["quote"])
        else:
            st.error(result.text)

# ---------------------------------------------------------------- Conflicts
elif page == "Conflict Review":
    st.header("Conflict Review")
    product_id = st.text_input("Product ID", key="conflict_pid")

    if st.button("Load Conflicts") and product_id:
        result = requests.get(f"{API_BASE}/products/{product_id}/conflicts")
        if result.ok:
            conflicts = result.json()["conflicts"]
            if conflicts:
                for attribute, value in conflicts.items():
                    st.warning(f"{attribute}: {value}")
            else:
                st.success("No conflicts detected")

    st.divider()
    approve_col, reject_col = st.columns(2)
    if approve_col.button("Approve Record") and product_id:
        result = requests.post(f"{API_BASE}/products/{product_id}/approve")
        st.success(result.json())
    if reject_col.button("Reject Record") and product_id:
        result = requests.post(f"{API_BASE}/products/{product_id}/reject")
        st.error(result.json())

# ---------------------------------------------------------------- Metrics
elif page == "Quality Metrics":
    st.header("Quality Metrics")
    response = requests.get(f"{API_BASE}/products")
    if response.ok:
        products = response.json()["products"]
        if products:
            avg_completeness = sum(p["completeness_score"] for p in products) / len(products)
            avg_confidence = sum(p["confidence_score"] for p in products) / len(products)
            review_pct = sum(1 for p in products if p["validation_status"] == "review_required") / len(products)

            c1, c2, c3 = st.columns(3)
            c1.metric("Avg completeness", f"{avg_completeness:.0%}")
            c2.metric("Avg confidence", f"{avg_confidence:.0%}")
            c3.metric("Needs review", f"{review_pct:.0%}")

            st.divider()
            st.subheader("Completeness & Confidence Distribution")
            df = pd.DataFrame([{
                "Product": p["product_id"], 
                "Completeness": p["completeness_score"],
                "Confidence": p["confidence_score"]
            } for p in products]).set_index("Product")
            st.bar_chart(df)

        else:
            st.info("No data yet")

# ---------------------------------------------------------------- Export
elif page == "Export Center":
    st.header("Export Center")
    
    st.subheader("File Export")
    export_format = st.selectbox("Format", ["json", "csv", "excel"])
    if st.button("Export Catalog"):
        result = requests.get(f"{API_BASE}/exports/{export_format}")
        if result.ok:
            st.success(f"Exported to {result.json()['path']} ({result.json()['count']} products)")
        else:
            st.error(result.text)

    st.divider()
    
    st.subheader("ERP / PIM Webhook Sync")
    webhook_url = st.text_input("Webhook URL", value="https://httpbin.org/post")
    if st.button("Sync to ERP"):
        st.info("Pushing data to webhook...")
        result = requests.post(f"{API_BASE}/exports/webhook", json={"webhook_url": webhook_url})
        if result.ok:
            st.success(result.json().get("message", "Success"))
        else:
            st.error(result.text)
