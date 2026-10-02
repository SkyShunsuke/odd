from .dit import DiT

def init_model(model_name, **kwargs):
    model_constructors = {
        'dit': DiT,
    }
    if model_name not in model_constructors:
        raise ValueError(f"Model {model_name} not recognized. Available models: {list(model_constructors.keys())}")
    return model_constructors[model_name](**kwargs)
