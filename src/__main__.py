import fire
import nltk
import json
from pathlib import Path
import tqdm
from typing import Tuple, List, Optional
from .chunker import ChunkerFather
from .indexer import InvertedIndex
from nltk.corpus import stopwords
from .helpers import tokenize_string
from .data_modules import ChunkData, MinimalSearchResults, MinimalSource, StudentSearchResults, StudentSearchResultsAndAnswer
from .llm_model import LLMModel
from pydantic import ValidationError


class RagCli():
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            self.stop_words = set(stopwords.words('english'))
        self.chunker = None
        self.chunks: List[ChunkData] = []
        self.indexer_obj = None
        self._model = None

    @property
    def model(self) -> LLMModel:
        if self._model is None:
            self._model = LLMModel("Qwen/Qwen3-0.6B")
        return self._model
    
    def index(self, max_chunk_size: int) -> None:
        if not isinstance(max_chunk_size, int) or max_chunk_size > 2000 or max_chunk_size < 4:
            print("max_chunk_size should be an int between 4 and 2000")
            return
        print("start indexing")
        self.chunker = ChunkerFather(max_chunk_size)
        self.chunks = self.chunker.chunker()
        self.chunker.save()
        self.indexer_obj = InvertedIndex(self.chunks, self.stop_words)
        self.indexer_obj.build()
        self.indexer_obj.save()
        print("Ingestion complete! Indices saved under data/processed/")
    
    def search(self, query: str, k: int=5) -> List[str]:
        if query is None or not str(query).strip():
            print("you must search for something")
            return []
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            print("k should be a positive integer")
            return []
        self.indexer_obj = InvertedIndex(self.chunks, self.stop_words)
        try:
            self.indexer_obj.load()
        except FileNotFoundError:
            print("index not found, run the `index` command first")
            return []
        tokens = tokenize_string(str(query), self.stop_words)
        if not tokens:
            print("the query has no searchable words")
            return []
        results: List[Tuple[int, float]] = self.indexer_obj.bm25_search(tokens, k)
        if not results:
            print("no results found for this query")
            return []
        output = []
        for chunk_index, score in results:
            file_p = self.indexer_obj.chunks[chunk_index].file_path
            start = self.indexer_obj.chunks[chunk_index].first_character_index
            end = self.indexer_obj.chunks[chunk_index].last_character_index
            output.append(f"{file_p} [{start}:{end}]")
        return output
    
    def search_dataset(self, dataset_path: str, k: int, save_directory: str) -> None:
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            print("k should be a positive integer")
            return
        try:
            with open(dataset_path, 'r', encoding="utf-8") as file:
                questions = json.load(file)['rag_questions']
        except FileNotFoundError:
            print(f"This path `{dataset_path}` is incorrect!!")
            return
        except (json.JSONDecodeError, UnicodeDecodeError):
            print(f"`{dataset_path}` is not a valid JSON file")
            return
        except (KeyError, TypeError):
            print(f"`{dataset_path}` must contain a `rag_questions` list")
            return
        if not isinstance(questions, list):
            print(f"`rag_questions` in `{dataset_path}` must be a list")
            return
        self.indexer_obj = InvertedIndex(self.chunks, self.stop_words)
        try:
            self.indexer_obj.load()
        except FileNotFoundError:
            print("index not found, run the `index` command first")
            return
        dataset_name = Path(dataset_path).stem
        all_results: List[MinimalSearchResults] = []
        for question in tqdm.tqdm(questions):
            if (not isinstance(question, dict)
                    or "question" not in question
                    or "question_id" not in question):
                print("skipping a malformed question entry")
                continue
            query = question['question']
            tokens = tokenize_string(query, self.stop_words)
            results = self.indexer_obj.bm25_search(tokens, k)
            all_results.append(
                MinimalSearchResults(
                    question_id=question["question_id"],
                    question=query,
                    retrieved_sources=[
                        MinimalSource(
                            file_path=self.indexer_obj.chunks[res[0]].file_path,
                            first_character_index=self.indexer_obj.chunks[res[0]].first_character_index,
                            last_character_index=self.indexer_obj.chunks[res[0]].last_character_index
                            ) for res in results]))
        output = StudentSearchResults(search_results=all_results, k=k)
        save_dir_path = Path(save_directory)
        save_dir_path.mkdir(parents=True, exist_ok=True)
        save_dir_path = save_dir_path / f"{dataset_name}.json"
        with open(save_dir_path, 'w') as file:
            file.write(output.model_dump_json(indent=2))
        print(f"Saved student_search_results to {save_dir_path}")


    def answer(self, query: str, k: int) -> str | List:
        if query is None or not str(query).strip():
            print("you must search for something")
            return []
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            print("k should be a positive integer")
            return []
        self.indexer_obj = InvertedIndex(self.chunks, self.stop_words)
        try:
            self.indexer_obj.load()
        except FileNotFoundError:
            print("index not found, run the `index` command first")
            return []
        tokens = tokenize_string(str(query), self.stop_words)
        if not tokens:
            print("the query has no searchable words")
            return []
        results: List[Tuple[int, float]] = self.indexer_obj.bm25_search(tokens, k)
        if not results:
            print("no results found for this query")
            return []
        resluts_contents = [self.indexer_obj.chunks[i].content for i, s in results]
        output = self.model.generate(query, resluts_contents, 256)
        return output
    
    def __get_chunk_content(self, file_path: str, start: int, end: int) -> str:
        with open(file_path, "r") as file:
            file_content = file.read()
        return file_content[start:end]
    
    def answer_dataset(self, student_search_results_path: str, save_directory: str) -> None:
        dataset_name_path = Path(student_search_results_path)
        if dataset_name_path.is_file():
            dataset_name = dataset_name_path.stem
        else:
            print("student_search_results_path must be a file")
            return
        output_dir = Path(save_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(student_search_results_path, 'r') as file:
                student_search_results = StudentSearchResults.model_validate_json(file.read())
        except ValidationError:
            print("student_search_results_path file is not a valide StudentSearchResults json model")
            return

        save_dir_path = output_dir / f"{dataset_name}.json"
        results = student_search_results.search_results
        if not results:
            print("run search_dataset command first")
            return
        k = student_search_results.k
        final_answers = []
        for r in tqdm.tqdm(results):
            question_id = r.question_id
            question = r.question
            retrieved_sources = r.retrieved_sources
            resluts_contents = [self.__get_chunk_content(c.file_path, c.first_character_index, c.last_character_index) for c in retrieved_sources]
            answer = self.model.generate(question, resluts_contents, 256)
            final_answers.append(
                MinimalAnswer(
                    question_id=question_id,
                    question=question,
                    retrieved_sources=retrieved_sources,
                    answer=answer))
        output = StudentSearchResultsAndAnswer(
            search_results=final_answers,
            k=k)
        with open(save_dir_path, "w") as file:
            file.write(output.model_dump_json(indent=2))
        print("done")   

    def evaluate(self, student_search_results_path: str, dataset_path: str) -> None:
        pass





# results = indexs.bm25_search(["walid"], 5)
# for chunk, score in results:
#     print(chunk.file_path)
#     print(score)
# print(indexs.chunks[1])
# print(indexs.term_frequencies[indexs.chunks[1]])

fire.Fire(RagCli)