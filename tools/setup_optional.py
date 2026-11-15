import argparse

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['translate']);args=parser.parse_args()
    import argostranslate.package
    argostranslate.package.update_package_index()
    package=next((p for p in argostranslate.package.get_available_packages() if p.from_code=='en' and p.to_code=='ko'),None)
    if package is None:raise RuntimeError('현재 Argos 목록에 직접 영한 모델이 없습니다. 대화 수정 창에서 번역을 입력할 수 있습니다.')
    argostranslate.package.install_from_path(package.download())
    print('English -> Korean translation package installed.')
if __name__=='__main__':main()
