from embed import embed
from pathlib import Path
import numpy as np
from numpy.linalg import norm
import json

# vector database
vector_db = Path(__file__).parent.parent.parent.joinpath("db", "vector_db", "vec_db.JSON")

pool_size = 50 #how large of a pool do you want

def dot_product(q_vec, c_vec):
    vec_1 = np.asarray(q_vec, dtype=float).reshape(-1)
    vec_2 = np.asarray(c_vec, dtype=float).reshape(-1)

    return np.dot(vec_1, vec_2) / (
        np.linalg.norm(vec_1) * np.linalg.norm(vec_2)
    )

def find_place(score, pool_of_closest_chunks):
    for index, chunks, in enumerate(pool_of_closest_chunks):
        if(chunks["score"] < score):
            print(f"insert index: {index}")
            return index
    return -1

def pull_closest_chunks(query, numeber_chunks_to_return=pool_size):
    query_vec = embed(query)
    
    if numeber_chunks_to_return > pool_size:
         numeber_chunks_to_return = pool_size

    with open(vector_db, "r", encoding="utf-8") as file:
        vec_db = json.load(file)

    chunks = vec_db["list"]

    pool_of_closest_chunks = []

    closest_score = -1
    furthest_score = 1
    
    for chunk in chunks:
        score = dot_product(query_vec, chunk["vector"])
        
        if score > closest_score: #if it's the closet chunk add it to front
            chunk["score"] = score
            pool_of_closest_chunks.insert(0,chunk)
            closest_score = score

        elif score > furthest_score: # if it's greater then the fruthest chunk find it's place
            #find spot
            chunk["score"] = score
            index = find_place(score, pool_of_closest_chunks)
            pool_of_closest_chunks.insert(index,chunk)

        elif len(pool_of_closest_chunks) < pool_size: #if less then furthest and theres still space add it to back
            chunk["score"] = score
            furthest_score = score
            pool_of_closest_chunks.append(chunk)

        if len(chunk) > pool_size:
                pool_of_closest_chunks.pop()

    return pool_of_closest_chunks[:numeber_chunks_to_return]