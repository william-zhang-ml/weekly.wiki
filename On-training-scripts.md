This is what a training script needs.

**Bare minimum**
- [ ] data loader
- [ ] model
- [ ] loss function for backprop
- [ ] save final weights (`.pt`, `.onnx`, etc)

**More-or-less non-negotiable for iteration**
- [ ] train/val loss and metric logging
- [ ] checkpoint saving and loading
- [ ] hyperparameter tracking

**Quality of life**
- [ ] configurable optimizer, scheduler, and criteria
- [ ] configurable augmentation scheme