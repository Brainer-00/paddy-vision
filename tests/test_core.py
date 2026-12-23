import tempfile
import io
import csv
import json
import hashlib
import base64
import struct
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from paddy import CLASSES
from training.data import make_manifest,read_manifest
from paddy.preprocessing import load_image

class DataTests(unittest.TestCase):
    def test_pinned_importer_label_mapping(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from training.acquire import extract
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            buffer=io.BytesIO()
            Image.new('RGB',(12,12),color='green').save(buffer,format='PNG')
            payload=buffer.getvalue()
            table=pa.table({'image':[{'bytes':payload,'path':f'{i}.png'} for i in range(5)],
                            'label':[0,3,4,8,9]})
            shard=base/'fixture.parquet';pq.write_table(table,shard)
            counts=extract([shard],base/'raw',expected=dict.fromkeys(CLASSES,1))
            self.assertEqual(counts,dict.fromkeys(CLASSES,1))
            self.assertEqual(len(list((base/'raw').rglob('*.png'))),4)
            self.assertTrue((base/'provenance.csv').exists())

    def test_portable_manifest_detects_source_mutation(self):
        from training.portable import restore,FIELDS
        from training.acquire import filehash
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'raw';rows=[]
            codes='T V E'.replace(' ','')*4
            for i,label in enumerate(CLASSES):
                (root/label).mkdir(parents=True)
                for j,split in enumerate(('train','val','test')):
                    index=3*i+j
                    name=f'train-00000-of-00002-{index:05d}.png'
                    file=root/label/name
                    Image.new('RGB',(12,12),color=(index*10,4,5)).save(file)
                    rows.append({'path':f'{label}/{name}','label':label,'split':split,'sha256_bytes':filehash(file),'group':index})
            expected=base/'expected.csv'
            with expected.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
            (base/'membership.json').write_text(json.dumps({'shard_row_index_membership':{'train-00000-of-00002':codes}}))
            ref=base/'reference.json'
            ref.write_text(json.dumps({'membership_file':'membership.json','n_rows':12,
                'group_ids_u16le_base64':base64.b64encode(struct.pack('<12H',*range(12))).decode(),
                'manifest_sha256':filehash(expected)}))
            result=restore(root,ref,base/'restore.csv')
            self.assertEqual(result.read_bytes(),expected.read_bytes())
            self.assertEqual(len(read_manifest(root,result,verify=True)),12)
            (root/rows[0]['path']).write_bytes(b'changed')
            with self.assertRaises(ValueError):restore(root,ref,base/'bad.csv')
            with self.assertRaises(ValueError):read_manifest(root,result,verify=True)

    def test_split_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'data';rng=np.random.default_rng(99)
            for label in CLASSES:
                d=root/label;d.mkdir(parents=True)
                for i in range(9):
                    Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(d/f'{i}.png')
            (root/CLASSES[0]/'duplicate.png').write_bytes((root/CLASSES[0]/'0.png').read_bytes())
            manifest=Path(tmp)/'split.csv'
            audit=make_manifest(root,manifest)
            self.assertEqual(len(audit['duplicates_removed']),1)
            rows=read_manifest(root,manifest,verify=True)
            self.assertEqual(len(rows),36)
            for split in ('train','val','test'):
                self.assertEqual({r['label'] for r in rows if r['split']==split},set(CLASSES))
            with self.assertRaises(FileExistsError):make_manifest(root,manifest)
            for mode in ('rgb','gaussian_canny'):
                self.assertEqual(load_image(root/CLASSES[0]/'0.png',224,mode).shape,(224,224,3))

class ModelTests(unittest.TestCase):
    def test_models(self):
        import tensorflow as tf
        from paddy.models import build,normalize,CAM_LAYERS
        from paddy.inference import gradcam,Predictor
        for arch in ('resnet50','dbla'):
            with self.subTest(arch=arch):
                tf.keras.backend.clear_session()
                model=build(arch,weights=None,size=64)
                x=normalize(tf.ones((1,64,64,3))*100,arch)
                y=model(x,training=False).numpy()
                self.assertEqual(y.shape,(1,4))
                np.testing.assert_allclose(y.sum(axis=1),[1],atol=1e-6)
                cam=gradcam(model,x,CAM_LAYERS[arch],0)
                self.assertTrue(np.isfinite(cam).all())
                self.assertGreaterEqual(cam.min(),0)
                self.assertLessEqual(cam.max(),1)
                with tempfile.TemporaryDirectory() as tmp:
                    file=Path(tmp)/'model.keras';model.save(file)
                    loaded=tf.keras.models.load_model(file,compile=False)
                    np.testing.assert_allclose(loaded(x,training=False).numpy(),y,atol=1e-6)
                    (Path(tmp)/'metadata.json').write_text(json.dumps({'architecture':arch,'classes':list(CLASSES),'config':{'image_size':64,'preprocessing':'rgb'}}))
                    predictor=Predictor(tmp)
                    result,heat=predictor.predict_pil(Image.new('RGB',(48,48),(20,80,40)),include_heatmap=True)
                    self.assertEqual(set(result['probabilities']),set(CLASSES))
                    self.assertTrue(np.isfinite(heat).all())

if __name__=='__main__': unittest.main()
