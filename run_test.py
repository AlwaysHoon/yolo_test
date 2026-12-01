import torch


def run_test():
    print("pytorch: ",torch.__version__)
    print("cuda: ",torch.version.cuda)
    print("available: ",torch.cuda.is_available())

    if torch.cuda.is_available():
        prop  = torch.cuda.get_device_properties(0)
        print("gpu : ",prop.name)
        print("vram : ",prop.total_memory / 1024**3, "GiB")
        print("architecture : ",torch.cuda.get_device_capability(0))
        print("supproted arch : ",torch.cuda.get_arch_list())
        
        a=torch.randn(1024,1024,device="cuda")

        b=torch.randn(1024,1024,device="cuda")

        c= a@b
        
        torch.cuda.synchronize()
        print("gpu test     : success")

    print("fin")

from ultralytics import YOLO
def test_yolo():
    weights = ["yolov8s.pt","yolo11s.pt","yolo26s.pt"] #129
    '''
    yolov8s: 129 layers, 11,166,560 parameters, 28.8 GFLOPs
    yolo11s: 181 layers,  9,458,752 parameters, 21.8 GFLOPs
    yolo26s: 260 layers, 10,009,784 parameters, 23.1 GFLOPs
    
    '''
    
    from pprint import pprint
    # for weight in weights: 
    #     print(f"Model: {weights}")
    #     model = YOLO(weight)
    #     model.info(detailed=True)
        
    #     pprint(model.model.yaml)
    # print(f"Model: {weights[0]}")
    model = YOLO(weights[2]) 
    model.info(detailed=True)
    
    # pprint(model.model.yaml)

        
if __name__ == "__main__":
    # test_yolo()
    
    import inspect

    from ultralytics.nn.modules import C2f, C3k2, Detect
    from ultralytics.nn.tasks import parse_model

    print(inspect.getfile(C2f))
    print(inspect.getfile(C3k2))
    print(inspect.getfile(Detect))
    print(inspect.getfile(parse_model))