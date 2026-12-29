"""Load one sealed standalone QUP policy without changing the scoring chain."""

import importlib
import json


class Registry:
    def __init__(self, path, method):
        self.path = path
        self.config = json.loads(path.read_text(encoding='utf-8'))
        if self.config['method'] != method:
            raise ValueError('The supplied QUP receipt is for a different method')
        self.module = importlib.import_module(self.config['module'])

    def uses(self, evidence):
        return evidence in self.config.get('evidence', ())

    def source_paths(self):
        imports = [self.module, *(importlib.import_module(name) for name in self.config.get('dependencies', ()))]
        return [self.path, *(module.__file__ for module in imports)]

    def apply(self, graph, method, implementation, **evidence):
        return self.module.apply(graph, method, **evidence)
