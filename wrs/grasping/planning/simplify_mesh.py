import argparse

import trimesh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--faces", type=int, default=10000)
    args = parser.parse_args()

    mesh = trimesh.load(args.input, force="mesh")
    mesh.process(validate=True)
    print("before:", len(mesh.vertices), "vertices,", len(mesh.faces), "faces")

    mesh = mesh.simplify_quadric_decimation(face_count=args.faces)
    mesh.process(validate=True)
    mesh.export(args.output)
    print("after:", len(mesh.vertices), "vertices,", len(mesh.faces), "faces")
    print("saved:", args.output)


if __name__ == "__main__":
    main()
