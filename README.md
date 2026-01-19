# An effective interactive brain cytoarchitectonic parcellation framework using pretrained foundation model


<img src="./assets/interactive_seg.jpg" width="640">

### core implementation: 
A pretrained DINOv3-B vision transformer serves as a frozen encoder. Multi-layer features from different depths are upsampled, aligned, and concatenated, then passed to a lightweight MLP head to produce the final segmentation mask. Sparse user-provided scribbles
are used to fine-tune the decoder, enabling rapid, interactive parcellation.


<img src="./assets/fig1.png" width="640">


### usage guide:
1.prepare weights from DIVOv3 model and your own dataset (label is not necessary)
2.for interactive segmentation, run 'interactive_seg.py'
3.for training a segmodel with your own dataset, run 'training.py' which requires label(partical annotated is fine, with unannotated regions as label 0)
