import streamlit as st
import numpy as np
import cv2
from imutils import perspective, contours
from scipy.spatial import distance as dist
import imutils
from PIL import Image

def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)

def measure_object_and_compare(image, reference_width, container_dims):
    image_cv = np.array(image)
    if image_cv.shape[2] == 4:
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGBA2BGR)
    else:
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    edged = cv2.Canny(gray, 50, 100)
    edged = cv2.dilate(edged, None, iterations=1)
    edged = cv2.erode(edged, None, iterations=1)

    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    (cnts, _) = contours.sort_contours(cnts)
    pixelsPerMetric = None
    object_dims = []
    orig = image_cv.copy()

    for c in cnts:
        if cv2.contourArea(c) < 100:
            continue
        box = cv2.minAreaRect(c)
        box = cv2.boxPoints(box)
        box = np.array(box, dtype="int")
        box = perspective.order_points(box)
        (tl, tr, br, bl) = box

        (tltrX, tltrY) = midpoint(tl, tr)
        (blbrX, blbrY) = midpoint(bl, br)
        (tlblX, tlblY) = midpoint(tl, bl)
        (trbrX, trbrY) = midpoint(tr, br)

        dA = dist.euclidean((tltrX, tltrY), (blbrX, blbrY))
        dB = dist.euclidean((tlblX, tlblY), (trbrX, trbrY))

        if pixelsPerMetric is None:
            pixelsPerMetric = dB / reference_width

        dimA = dA / pixelsPerMetric
        dimB = dB / pixelsPerMetric
        object_dims.append((dimA, dimB, box))

    if len(object_dims) == 0:
        return None, None, None

    length_obj, width_obj, best_box = max(object_dims, key=lambda x: x[0]*x[1])

    # Draw box and annotations
    for (x, y) in best_box:
        cv2.circle(orig, (int(x), int(y)), 8, (0, 0, 255), -1)
    label_length = f"{length_obj:.2f} cm"
    label_width = f"{width_obj:.2f} cm"
    cv2.putText(orig, label_length, (int(best_box[0][0]), int(best_box[0][1]-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(orig, label_width, (int(best_box[1][0]), int(best_box[1][1]-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    annotated_image = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)

    container_length, container_width, container_height = container_dims
    fits_length = length_obj <= container_length
    fits_width = width_obj <= container_width
    fits = fits_length and fits_width

    return annotated_image, (length_obj, width_obj), fits

# Streamlit Interface
st.title("Object Fit Checker with Camera Image")

st.write(
    "Upload a photo of your object **with a known-size reference object** (such as a credit card or A4 sheet) on the same plane. "
    "Enter the real width of the reference object, and your box/container dimensions, to check if the object will fit."
)

image_file = st.file_uploader("Upload image (JPG/PNG)", type=["jpg", "jpeg", "png"])
ref_width_cm = st.number_input("Width of reference object (cm) [e.g. credit card = 8.56]", min_value=0.1, value=8.56, step=0.01)
st.markdown("**Enter container dimensions in cm:**")
container_length = st.number_input("Container length", min_value=0.1, value=20.0, step=0.01)
container_width = st.number_input("Container width", min_value=0.1, value=12.0, step=0.01)
container_height = st.number_input("Container height", min_value=0.1, value=10.0, step=0.01)

if image_file is not None:
    image = Image.open(image_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    result = measure_object_and_compare(
        image,
        ref_width_cm,
        (container_length, container_width, container_height)
    )
    if result[0] is None:
        st.error("No valid object detected for measurement. Try a clearer image.")
    else:
        annotated_image, (length_obj, width_obj), fits = result
        st.image(annotated_image, caption="Measured Object (with annotations)", use_column_width=True)
        st.markdown("**Measurement Results:**")
        table = f"""
        | Object Length (cm) | Object Width (cm) | Container Length (cm) | Container Width (cm) | Container Height (cm) | Fits on Base? |
        |-------------------|------------------|----------------------|---------------------|----------------------|---------------|
        | {length_obj:.2f}            | {width_obj:.2f}           | {container_length:.2f}             | {container_width:.2f}            | {container_height:.2f}             | {'Yes' if fits else 'No'}         |
        """
        st.markdown(table)
        if fits:
            st.success("The object **fits on the base** of the container.")
        else:
            st.error("The object **does NOT fit** on the base of the container.")

st.markdown("""
---
**Instructions:**
- Place the object and a reference (e.g., credit card) flat in the same image.
- Ensure the image is taken from above, without angle.
- Enter accurate dimensions for best results.
""")
