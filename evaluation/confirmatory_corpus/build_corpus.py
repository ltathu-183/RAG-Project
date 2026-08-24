"""Build the new confirmatory corpus without invoking any retrieval model."""
from pathlib import Path
import importlib.util

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"public_finance_corpus"/"build_corpus.py"
spec=importlib.util.spec_from_file_location("public_builder",SOURCE)
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
module.ROOT=HERE; module.RAW=HERE/"raw"; module.RAW.mkdir(exist_ok=True)

if __name__=="__main__": module.main()
