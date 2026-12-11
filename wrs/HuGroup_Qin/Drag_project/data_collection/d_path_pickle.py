"""读取 D_path 文件：支持单条 pickle(list) 或与 append_save 一致的多段顺序 dump。"""
import pickle


def iter_d_path_records(path):
    """顺序 unpickle，逐条 yield record，不把整份 D_path 拼成 list（省内存）。"""
    with open(path, "rb") as f:
        while True:
            try:
                obj = pickle.load(f)
            except EOFError:
                break
            if isinstance(obj, list):
                for rec in obj:
                    yield rec
            else:
                yield obj


def load_d_path_records(path):
    return list(iter_d_path_records(path))
