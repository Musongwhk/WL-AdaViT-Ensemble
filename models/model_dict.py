from models.FAIR_model1 import FAIR_model1
from models.FAIR_model2 import FAIR_model2
from models.FAIR_model3 import FAIR_model3

class ModelDict:
    def __init__(self):
        self.model_dict = {
            'FAIR_model1': FAIR_model1,  # ViT + AdaLN
            'FAIR_model2': FAIR_model2,  # ViT + AdaLN + CNN
            'FAIR_model3': FAIR_model3   # ViT without convergence maps + AdaLN
        }

    def get_model(self, args):
        return self.model_dict[args.model](args)