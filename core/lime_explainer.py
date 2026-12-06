import numpy as np


def lime_attributions(predict, background, features, classes, x, target, seed, samples):
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        background, feature_names=list(features), class_names=list(classes),
        mode="classification", discretize_continuous=False, feature_selection="none",
        sample_around_instance=True, random_state=seed)
    result = explainer.explain_instance(
        x, predict, labels=(target,), num_features=x.size, num_samples=samples)
    vector = np.zeros(x.size)
    for index, weight in result.local_exp[target]:
        vector[index] = weight
    return vector, float(result.intercept[target]), float(result.score), float(result.local_pred[0])
