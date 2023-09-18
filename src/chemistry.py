from bs4 import BeautifulSoup
import requests
from rdkit import Chem
from rdkit.Chem import Draw


def get_structure(compound_id):
    base_url = 'https://www.hit2lead.com/search.asp?db=SC&SearchPage=structure&id='
    page = requests.get(base_url + compound_id)
    soup = BeautifulSoup(page.content, 'html.parser')
    molfile = soup.find('input', {'id': 'molfile'}).get('value')

    with open('data/chem_structures/'+compound_id+'_structure.txt', "w") as text_file:
        text_file.write(molfile)
    return molfile


def get_smiles(compound_id):
    try:
        with open('data/chem_structures/'+str(compound_id)+'_structure.txt', 'r') as text_file:
            molfile = text_file.read()

    except FileNotFoundError:
        print('Loading strucutre from ChemBridge')
        molfile = get_structure(compound_id)

    m = Chem.MolFromMolBlock(molfile)
    return Chem.MolToSmiles(m)


def draw_compound(compound_id):

    try:
        with open('data/chem_structures/'+str(compound_id)+'_structure.txt', 'r') as text_file:
            molfile = text_file.read()

    except FileNotFoundError:
        print('Loading strucutre from ChemBridge')
        molfile = get_structure(compound_id)

    m = Chem.MolFromMolBlock(molfile)

    img = Draw.MolToImage(m, size=(600, 600))
    img = img.convert("RGBA")
    datas = img.getdata()

    newData = []
    for item in datas:
        if item[0] == 255 and item[1] == 255 and item[2] == 255:
            newData.append((255, 255, 255, 0))
        else:
            newData.append(item)

    img.putdata(newData)

    return img


def compound_grid(compound_ids, molsPerRow=6, transparent=False):
    dopts = Draw.rdMolDraw2D.MolDrawOptions()
    dopts.legendFontSize = 80
    mols = {}
    for compound_id in compound_ids:
        try:
            with open('data/chem_structures/'+str(compound_id)+'_structure.txt', 'r') as text_file:
                molfile = text_file.read()

        except FileNotFoundError:
            print('Loading strucutre from chembridge')
            molfile = get_structure(compound_id)
        mols[compound_id] = Chem.MolFromMolBlock(molfile)

    img = Draw.MolsToGridImage(list(mols.values()), molsPerRow=molsPerRow, subImgSize=(600, 600),
                               legends=list(mols.keys()), returnPNG=False, drawOptions=dopts)

    if transparent:
        img = img.convert("RGBA")
        datas = img.getdata()

        newData = []
        for item in datas:
            if item[0] == 255 and item[1] == 255 and item[2] == 255:
                newData.append((255, 255, 255, 0))
            else:
                newData.append(item)

        img.putdata(newData)

    return img
