from roboflow import Roboflow

# American sign language letters
from roboflow import Roboflow
rf = Roboflow(api_key="ajfj1E1gJnQybPMZvh4f")
project = rf.workspace("david-lee-d0rhs").project("american-sign-language-letters")
version = project.version(1)
dataset = version.download("yolov8")