from pathlib import Path
from typing import List
from collections.abc import Iterator
from .data_modules import ChunkData
from . import constants
import pickle
import tqdm
import re


separators = [
    "\nclass ",
    "\ndef ",
    "\nasync def ",
    "\n@",
    "\n\tdef ",
    "\n\tasync def ",
    "\n\t@",
    "\n    def ",
    "\n    async def ",
    "\n    @",
    "\n\n",           # 5. Double newlines (logical code blocks / imports)
    "\n",             # 6. Single lines
    " ",              # 7. Words / tokens
]

class ChunkerFather():
    def __init__(self, max_chunk_size: int=2000) -> None:
        self.__validate_data_directory()
        self.chunks: List[ChunkData] = []
        self.max_chunk_size = max_chunk_size
        self.overlap = int(self.max_chunk_size * 0.20)
        self.valid_files_path: List[Path] = self.__get_valid_files_path()
        if not self.valid_files_path:
            raise ValueError(f"no supported supported files found in {constants.VLLM_DATA}")

    def __validate_data_directory(self) -> None:
        if not constants.VLLM_DATA.exists():
            raise FileNotFoundError(f"Data directory not found: {constants.VLLM_DATA}")

        if not constants.VLLM_DATA.is_dir():
            raise NotADirectoryError(f"Expected a directory, got: {constants.VLLM_DATA}")

    def __get_valid_files_path(self) -> List[Path]:
        # get all the valide python, text and markdown files to iterat through them later
        files: Iterator[Path] = constants.VLLM_DATA.rglob("*")
        valid_files: List[Path] = []
        for f in files:
            if f.is_file() and f.name.lower().endswith((".py", ".md", ".markdown", ".txt")):
                valid_files.append(f)
        return valid_files

    def chunker(self) -> List[ChunkData]:
        for data_file in tqdm.tqdm(self.valid_files_path, desc="Chunking"):
            if not data_file.is_file() or not data_file.exists():
                continue
            path_obj = data_file.relative_to(constants.SOURCE_PATH)
            try:
                with data_file.open(encoding="utf-8") as file:
                    file_content = file.read()
            except Exception as e:
                print(e)
                continue
            if not file_content:
                continue
            if path_obj.name.lower().endswith(".py"):
                self.recursive_chunker(file_content, str(path_obj))
            else:
                self.files_chunker(file_content, str(path_obj))
        return self.chunks

    def recursive_chunker(self, content: str, path: str, current_sep_index: int=0, first_start: int=0) -> None:
        if len(content) <= self.max_chunk_size:
            start = first_start
            end = len(content) + first_start
            if content.strip():
                self.chunks.append(ChunkData(file_path=path, first_character_index=start, last_character_index=end, content=content))
            return
        if current_sep_index >= len(separators):
            self.files_chunker(content, path, first_start)
            return
        sep = separators[current_sep_index]
        splits = re.split(f"(?={re.escape(sep)})", content)

        current_chunk = ""
        current_start = first_start
        position = first_start
        
        for split in splits:
            if len(split) > self.max_chunk_size:
                if current_chunk.strip():
                    self.chunks.append(
                        ChunkData(
                            file_path=path,
                            first_character_index=current_start,
                            last_character_index=len(current_chunk) + current_start,
                            content=current_chunk))
                self.recursive_chunker(split, path, current_sep_index + 1, position)
                current_chunk = ""
                current_start = position + len(split)
            elif len(current_chunk) + len(split) <= self.max_chunk_size:
                current_chunk += split
            else:
                if current_chunk.strip():
                    self.chunks.append(
                        ChunkData(
                            file_path=path,
                            first_character_index=current_start,
                            last_character_index=len(current_chunk) + current_start,
                            content=current_chunk))
                current_chunk = split
                current_start = position
            position += len(split)
        if current_chunk.strip():
            self.chunks.append(
                    ChunkData(
                        file_path=path,
                        first_character_index=current_start,
                        last_character_index=len(current_chunk) + current_start,
                        content=current_chunk))
            
            
        
            
    def files_chunker(self, content: str, path: str, first_start: int=0) -> None:
        content_size = len(content)
        step_size = self.max_chunk_size - self.overlap
        if step_size <= 0:
            raise ValueError("the overlap mustnot be greater or equal to the chunk size")
        if len(content) <= self.max_chunk_size and len(content) > 0:
            start = first_start
            end = start + len(content)
            self.chunks.append(ChunkData(file_path=path, first_character_index=start, last_character_index=end, content=content))
            return
        
        for i in range(0, (content_size - self.overlap), step_size):
            start = i
            chunk_content = content[i:i+self.max_chunk_size]
            end = start+len(chunk_content)+first_start
            self.chunks.append(ChunkData(file_path=path, first_character_index=start+first_start, last_character_index=end, content=chunk_content))
    
    def save(self) -> None:
        constants.PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)
        with open(constants.CHUNKS_CACHE_PATH, "wb") as file:
            pickle.dump(self.chunks, file)
            
                
        
            

