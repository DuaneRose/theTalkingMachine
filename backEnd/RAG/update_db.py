from embed import embed
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime, date
import json

storage = Path(__file__).parent.parent.parent.joinpath("db", "storage")
vector_db = Path(__file__).parent.parent.parent.joinpath("db", "vector_db", "vec_db.JSON")
splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="o200k_base",
    chunk_size=200, #tokens
    chunk_overlap=50, #tokens
)

#add file
def add_file(file_name):
    file_path = Path(storage).joinpath(file_name)
    reader = PdfReader(file_path)

    for num, page in enumerate(reader.pages):
        text = page.extract_text()
        length = len(reader.pages) # number of pages
        
        # now time to chunk
        text_chunks: list[str] = splitter.split_text(text)
        for chunk_num, chunk in enumerate(text_chunks):
            # chunk object
            data = {"chunk_id": f"{file_name}_page{num}_chunk{chunk_num}",
                    "text": chunk,
                    "vector": embed(chunk),
                    "metadata":{
                        "file": file_name,
                        "page_num": num,
                        "chunk_num": chunk_num,
                        "time_stamp": datetime.now().isoformat(),
                        "date": date.today().isoformat()
                        }
                    }

            with open(vector_db, "r", encoding="utf-8") as file:
                vec_db = json.load(file)
                
            vec_db["list"].append(data)  

            with open(vector_db, "w", encoding="utf-8") as file:
                json.dump(vec_db, file, indent=2)        

#delete file
def delete_file(file_name):
    with open(vector_db, "r", encoding="utf-8") as file:
                vec_db = json.load(file)
                
    chunks = vec_db["list"]

    chunks = [
        chunk for chunk in chunks
        if chunk["metadata"]["file"] != file_name
    ]

    vec_db["list"] = chunks

    with open(vector_db, "w", encoding="utf-8") as file:
        json.dump(vec_db, file, indent=2) 

add_file("sotr.pdf")