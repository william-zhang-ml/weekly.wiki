## Simple example

```
import yaml
import main, outputs


out = outputs.Output('./outputs/', '20001122-000000')
with open(out.config_path, 'r', encoding='utf-8') as file:
    CONFIG = yaml.safe_load(file)

checkpoint = out.get_checkpoint(150)  # 1-indexed epoch
network = main.get_network(CONFIG['arch_name'])
network.load_state_dict(checkpoint['network'])
network.eval()
```

## Checkpoint ensembling
```
import yaml
import main, outputs


out = outputs.Output('./outputs/', '20001122-000000')
with open(out.config_path, 'r', encoding='utf-8') as file:
    CONFIG = yaml.safe_load(file)

ensemble = []
for epoch in [50, 100, 150]:
    checkpoint = out.get_checkpoint(epoch)  # 1-indexed epoch
    network = main.get_network(CONFIG['arch_name'])
    network.load_state_dict(checkpoint['network'])
    network.eval()
    ensemble.append(network)
```